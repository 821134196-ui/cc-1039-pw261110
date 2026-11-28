#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多团队共享集群演练:空闲 CPU 借用、限时收回与节点维护
=====================================================

集群:4 节点 × 12 CPU = 48 CPU。
团队 A / B / C 保底配额各 12(合计 36 ≤ 48 - 12,即留出一台整机的余量,
保证任意单节点维护时,所有保底需求仍能放下 —— N+1 规划)。

初始(t=0):
  A 用 6(a1,a2),B 用 6(b1,b2) —— 都没用满保底;
  C 用 28(c1..c10):12 保底 + 16 借入(A/B 暂时空闲的配额 + 公共余量)。

t=2 同时发生两件事:
  * A、B 的保底需求同时回归(各 +6,都要拿满 12)
    -> 需要从 C 借入的 16 CPU 中收回 12;
  * 节点 N1 进入维护 -> 上面的 a1,a2,b1,b2(共 12 CPU)必须迁走,
    且要"留出够放置被搬走进程的空间"。

对比两种收回策略:
  instant  即时收满:一个 tick 内收回全部欠款,容量立即交给排队的保底需求,
           不做迁移预留,排水与新需求同等抢容量;
  gradual  限时渐进:在窗口 W=4 个 tick 内分批收回(限时收回),
           并为待迁移任务预留等量空间(迁移预留),迁移放置优先于新需求。

程序输出:继续运行 / 被逐步收回 / 无法放置的任务清单,
并解释为什么"即时收满配额"可能让维护迟迟结束不了。
"""
from __future__ import annotations

from dataclasses import dataclass

HORIZON = 10          # 仿真时长(tick)
MAINT_TICKS = 3       # 节点排空后,维护本身持续的 tick 数
RECLAIM_WINDOW = 4    # 限时收回窗口 W:保底方须在 W 个 tick 内拿回配额


# ---------------------------------------------------------------- 模型

@dataclass
class Task:
    tid: str
    team: str
    cpu: int
    borrowed: bool = False       # 放置时是否占用借入配额(而非本队保底)
    node: str | None = None
    running: bool = False
    ready_at: int = 0            # 被收回后重新排队,冷却到该 tick 才可再放置


@dataclass
class Node:
    nid: str
    cap: int
    state: str = "normal"        # normal / draining(排水中) / maintenance(维护中)
    back_at: int | None = None   # 维护完成、恢复服务的 tick
    drained_at: int | None = None
    returned_at: int | None = None


class Sim:
    def __init__(self, policy: str):
        assert policy in ("instant", "gradual")
        self.policy = policy
        self.t = 0
        self.nodes = {f"N{i}": Node(f"N{i}", 12) for i in range(1, 5)}
        self.guarantee = {"A": 12, "B": 12, "C": 12}
        self.tasks: dict[str, Task] = {}
        self.arrival: dict[str, int] = {}
        self.log: list[str] = []
        self.preempted: list[tuple[str, int]] = []   # (tid, tick)
        self.reclaimed_cpu = 0
        self.reclaim_target = 0
        self.reclaim_deadline: int | None = None
        self.reclaim_plan: dict[int, list[str]] = {}
        self._fail_noted: set[str] = set()
        self._defer_noted: set[str] = set()
        self._met: dict[str, bool] = {}
        self.satisfied_at: dict[str, int] = {}
        self._build_initial()

    # ---------------- 基础查询 ----------------
    def team_used(self, team: str) -> int:
        return sum(t.cpu for t in self.tasks.values() if t.team == team and t.running)

    def team_guaranteed_running(self, team: str) -> int:
        return sum(t.cpu for t in self.tasks.values()
                   if t.team == team and t.running and not t.borrowed)

    def team_demand(self, team: str) -> int:
        return sum(t.cpu for t in self.tasks.values() if t.team == team)

    def node_used(self, nid: str) -> int:
        return sum(t.cpu for t in self.tasks.values() if t.running and t.node == nid)

    def node_free(self, nid: str) -> int:
        return self.nodes[nid].cap - self.node_used(nid)

    def normal_nids(self) -> list[str]:
        return [n.nid for n in self.nodes.values() if n.state == "normal"]

    def total_free_normal(self) -> int:
        return sum(self.node_free(nid) for nid in self.normal_nids())

    def on_node(self, nid: str) -> list[Task]:
        return [t for t in self.tasks.values() if t.running and t.node == nid]

    def pending(self) -> list[Task]:
        return sorted((t for t in self.tasks.values() if not t.running),
                      key=lambda t: (self.arrival[t.tid], t.tid))

    def reserve_needed(self) -> int:
        """维护节点上尚未迁走的保底任务 CPU 总量 —— 必须为它们留出的落点空间。"""
        return sum(t.cpu for n in self.nodes.values() if n.state == "draining"
                   for t in self.on_node(n.nid) if not t.borrowed)

    # ---------------- 初始布局 ----------------
    def _build_initial(self):
        spec = ([("a1", "A", 3), ("a2", "A", 3),
                 ("b1", "B", 3), ("b2", "B", 3),
                 ("c1", "C", 6), ("c2", "C", 6)]
                + [(f"c{i}", "C", 2) for i in range(3, 11)])
        for tid, team, cpu in spec:
            self.tasks[tid] = Task(tid, team, cpu)
            self.arrival[tid] = 0
        for tid in self.tasks:                      # first-fit 放置
            tk = self.tasks[tid]
            tk.borrowed = self.team_used(tk.team) >= self.guarantee[tk.team]
            self._fit(tk)

    def _fit(self, tk: Task) -> str | None:
        for nid in self.normal_nids():
            if self.node_free(nid) >= tk.cpu:
                tk.node, tk.running = nid, True
                return nid
        return None

    # ---------------- t=2 事件注入 ----------------
    def inject_events(self):
        self.log.append(f"[t={self.t}] !! A、B 保底需求同时回归(各 +6 CPU:a3,a4 / b3,b4);"
                        f"同一时刻 N1 进入维护,需要排空")
        for tid, team in [("a3", "A"), ("a4", "A"), ("b3", "B"), ("b4", "B")]:
            self.tasks[tid] = Task(tid, team, 3)
            self.arrival[tid] = self.t
        self.nodes["N1"].state = "draining"
        for tk in self.on_node("N1"):               # 维护节点上的借入任务立即收回
            if tk.borrowed:
                self._preempt(tk, "维护节点上的借入任务被立即收回")
        self.reclaim_target = sum(self._deficit(tm) for tm in self.guarantee)
        self.reclaim_deadline = self.t + RECLAIM_WINDOW
        self._make_reclaim_plan()
        self._track_satisfaction()   # 需求跳变后立即重记保底满足状态

    def _deficit(self, team: str) -> int:
        return max(0, min(self.team_demand(team), self.guarantee[team])
                   - self.team_guaranteed_running(team))

    @staticmethod
    def _natkey(t: "Task"):
        num = "".join(ch for ch in t.tid if ch.isdigit())
        return (t.cpu, int(num) if num else 0, t.tid)

    def _make_reclaim_plan(self):
        # 收回顺序:小任务优先(减少超额收回),同规格按编号自然序
        borrowed = sorted((t for t in self.tasks.values() if t.running and t.borrowed),
                          key=self._natkey)
        need, bi = self.reclaim_target, 0
        if self.policy == "instant":
            picked, got = [], 0
            while got < need and bi < len(borrowed):
                picked.append(borrowed[bi].tid)
                got += borrowed[bi].cpu
                bi += 1
            self.reclaim_plan = {self.t: picked}
            self.log.append(f"[t={self.t}] 收回计划(即时收满):本 tick 一次性收回 "
                            f"{got} CPU -> {', '.join(picked)}")
        else:
            reclaimed, plan = 0, {}
            for w in range(RECLAIM_WINDOW):
                tick = self.t + w
                amount = -(-(need - reclaimed) // (RECLAIM_WINDOW - w))  # 本批应收回(向上取整)
                picked, got = [], 0
                while got < amount and bi < len(borrowed):
                    picked.append(borrowed[bi].tid)
                    got += borrowed[bi].cpu
                    reclaimed += borrowed[bi].cpu
                    bi += 1
                if picked:
                    plan[tick] = picked
                if reclaimed >= need:
                    break
            self.reclaim_plan = plan
            desc = "; ".join(f"t={k}: {', '.join(v)}" for k, v in sorted(plan.items()))
            self.log.append(f"[t={self.t}] 收回计划(限时渐进):共 {need} CPU,窗口 W={RECLAIM_WINDOW} "
                            f"(截止 t={self.reclaim_deadline})-> {desc}")

    # ---------------- 收回与放置 ----------------
    def _preempt(self, tk: Task, why: str):
        tk.running = False
        node, tk.node = tk.node, None
        tk.ready_at = self.t + 1
        self.preempted.append((tk.tid, self.t))
        if tk.borrowed:
            self.reclaimed_cpu += tk.cpu
        deadline = f",截止 t={self.reclaim_deadline}" if self.reclaim_deadline is not None else ""
        self.log.append(f"[t={self.t}] 收回 {tk.tid}({tk.team}, {tk.cpu} CPU, 借入) @{node}"
                        f" —— {why};累计收回 {self.reclaimed_cpu}/{self.reclaim_target} CPU{deadline}")

    def _try_place(self, tk: Task, for_migration: bool = False) -> bool:
        # 迁移预留:渐进策略下,非迁移放置不得动用为待迁移任务预留的空间
        if not for_migration and self.policy == "gradual":
            if self.total_free_normal() - tk.cpu < self.reserve_needed():
                return False
        return self._fit(tk) is not None

    def place_migrations(self):
        for n in self.nodes.values():
            if n.state != "draining":
                continue
            for tk in sorted(self.on_node(n.nid), key=lambda t: (t.borrowed, t.tid)):
                if tk.borrowed:
                    continue
                if self._try_place(tk, for_migration=True):
                    self.log.append(f"[t={self.t}] 迁移 {tk.tid}({tk.team}, {tk.cpu} CPU, 保底): "
                                    f"{n.nid} -> {tk.node}")
                elif tk.tid not in self._fail_noted:
                    self._fail_noted.add(tk.tid)
                    free = {nid: self.node_free(nid) for nid in self.normal_nids()}
                    self.log.append(f"[t={self.t}] 迁移受阻 {tk.tid}({tk.team}, {tk.cpu} CPU, 保底): "
                                    f"正常节点空闲 {free},无处安放(此后每 tick 重试)")

    def place_pending_guaranteed(self):
        for tk in self.pending():
            if tk.borrowed or self.t < tk.ready_at:
                continue
            if self._try_place(tk):
                self.log.append(f"[t={self.t}] 放置 {tk.tid}({tk.team}, {tk.cpu} CPU, 保底需求) "
                                f"-> {tk.node}")
            elif tk.tid not in self._defer_noted:
                self._defer_noted.add(tk.tid)
                rsv = self.reserve_needed()
                why = (f"迁移预留保护中(预留 {rsv} CPU 给待迁出任务)"
                       if rsv > 0 and self.policy == "gradual"
                       else "正常节点空闲不足/碎片化")
                self.log.append(f"[t={self.t}] 暂缓 {tk.tid}({tk.team}, {tk.cpu} CPU, 保底需求):{why}")

    def place_pending_borrowed(self):
        # 只要还有保底需求没放下,借入任务就让路
        if any(not t.borrowed for t in self.pending()):
            return
        for tk in self.pending():
            if not tk.borrowed or self.t < tk.ready_at:
                continue
            if self._try_place(tk):
                self.log.append(f"[t={self.t}] 重新借入 {tk.tid}({tk.team}, {tk.cpu} CPU) "
                                f"-> {tk.node}(利用空闲容量)")

    def check_drains(self):
        for n in self.nodes.values():
            if n.state == "draining" and not self.on_node(n.nid):
                n.state = "maintenance"
                n.drained_at = self.t
                n.back_at = self.t + MAINT_TICKS
                self.log.append(f"[t={self.t}] {n.nid} 排空完成,维护开始,预计 t={n.back_at} 恢复")

    # ---------------- 主循环 ----------------
    def tick(self):
        for n in self.nodes.values():               # 维护结束的节点恢复服务
            if n.state == "maintenance" and self.t >= (n.back_at or 0):
                n.state, n.back_at = "normal", None
                n.returned_at = self.t
                self.log.append(f"[t={self.t}] {n.nid} 维护完成,恢复服务")
        if self.t == 2:
            self.inject_events()
        for tid in self.reclaim_plan.get(self.t, []):   # 执行本 tick 的收回计划
            self._preempt(self.tasks[tid], "按计划收回借入配额")
        if self.policy == "gradual":                # 渐进:迁移优先于新需求
            self.place_migrations()
            self.place_pending_guaranteed()
        else:                                       # 即时:新需求先吃容量,排水自谋生路
            self.place_pending_guaranteed()
            self.place_migrations()
        self.place_pending_borrowed()
        self.check_drains()
        self._track_satisfaction()
        self._snapshot()

    def _track_satisfaction(self):
        for tm in self.guarantee:
            met = (self.team_guaranteed_running(tm)
                   >= min(self.team_demand(tm), self.guarantee[tm]))
            if met and not self._met.get(tm, False):
                self.satisfied_at[tm] = self.t
            self._met[tm] = met

    def _snapshot(self):
        mark = {"normal": "", "draining": "†排水中", "maintenance": "†维护中"}
        parts = [f"{n.nid}{mark[n.state]}:{self.node_used(n.nid)}/{n.cap}"
                 for n in self.nodes.values()]
        pend = " ".join(t.tid for t in self.pending()) or "-"
        used = sum(self.node_used(nid) for nid in self.nodes)
        self.log.append(f"[t={self.t}]    " + "  ".join(parts)
                        + f" | 运行 {used}/48 | 排队: {pend}")

    def run(self):
        for t in range(HORIZON):
            self.t = t
            self.tick()

    # ---------------- 报告 ----------------
    def report(self):
        title = ("即时收满配额(无迁移预留)" if self.policy == "instant"
                 else f"限时渐进收回(W={RECLAIM_WINDOW})+ 迁移预留")
        print(f"\n{'=' * 76}\n策略:{title}\n{'=' * 76}")
        init = ("N1: [a1 a2 b1 b2]  N2: [c1 c2]  N3: [c3..c8]  N4: [c9 c10]\n"
                "用量:A=6/12,B=6/12,C=28(保底 12 + 借入 16);集群运行 40/48")
        print(f"初始布局:{init}\n")
        for line in self.log:
            print(line)

        print("\n--- 结果汇总 ---")
        print("【继续运行的任务】")
        for tm in ("A", "B", "C"):
            g = sorted(t.tid for t in self.tasks.values()
                       if t.team == tm and t.running and not t.borrowed)
            b = sorted(t.tid for t in self.tasks.values()
                       if t.team == tm and t.running and t.borrowed)
            parts = []
            if g:
                parts.append(f"保底 {' '.join(g)}")
            if b:
                parts.append(f"借入 {' '.join(b)}")
            print(f"  {tm}({'/'.join(parts) if parts else '无'})"
                  f"  —— 共 {self.team_used(tm)} CPU")

        print("【被收回的任务(借入配额,按 tick 分批)】")
        by_tick: dict[int, list[str]] = {}
        for tid, tick in self.preempted:
            by_tick.setdefault(tick, []).append(tid)
        if by_tick:
            for tick in sorted(by_tick):
                tids = sorted(by_tick[tick])
                repl = [x for x in tids if self.tasks[x].running]
                note = f"(其中 {', '.join(sorted(repl))} 后来又借到空闲重新运行)" if repl else ""
                print(f"  t={tick}: {', '.join(tids)}{note}")
        else:
            print("  无")

        print("【无法放置的任务】")
        stuck = [(t, n) for n in self.nodes.values() if n.state == "draining"
                 for t in self.on_node(n.nid)]
        any_bad = False
        for tk, n in stuck:
            any_bad = True
            free = {nid: self.node_free(nid) for nid in self.normal_nids()}
            print(f"  {tk.tid}({tk.team}, {tk.cpu} CPU, 保底):需迁出 {n.nid},"
                  f"但正常节点空闲仅剩 {free} —— 迁移落点被新需求占掉,无预留保护")
        for tk in self.pending():
            any_bad = True
            if tk.borrowed:
                print(f"  {tk.tid}({tk.team}, {tk.cpu} CPU, 借入):借入配额已被收回,"
                      f"集群无可借空闲,重新排队中")
            else:
                print(f"  {tk.tid}({tk.team}, {tk.cpu} CPU, 保底):正常节点空闲不足/碎片化")
        if not any_bad:
            print("  无")

        print("【维护状态】")
        for n in self.nodes.values():
            if n.returned_at is not None:
                print(f"  {n.nid}:t={n.drained_at} 排空完成,t={n.returned_at} 维护结束恢复服务 ✓")
            elif n.state == "draining":
                left = ", ".join(sorted(t.tid for t in self.on_node(n.nid)))
                print(f"  {n.nid}:到仿真结束(t={HORIZON - 1})仍未排空(剩 {left}),"
                      f"维护无法开始 —— 完成时间失去上界 ✗")
            elif n.state == "maintenance":
                print(f"  {n.nid}:已排空,维护进行中,预计 t={n.back_at} 恢复")
            else:
                print(f"  {n.nid}:正常服务中")

        print("【保底需求满足时刻】" +
              (f"(要求:不晚于截止时间 t={self.reclaim_deadline})"
               if self.reclaim_deadline is not None else ""))
        for tm in ("A", "B"):
            at = self.satisfied_at.get(tm)
            if at is None:
                print(f"  {tm}:未满足 ✗")
            else:
                ok = (self.reclaim_deadline is None or at <= self.reclaim_deadline)
                extra = ""
                if tm == "B" and self.policy == "instant":
                    extra = "(但 b1,b2 困在维护节点 N1 上,无法迁出)"
                print(f"  {tm}:t={at} {'✓' if ok else '✗ 超期'} {extra}")


def explain(sim_i: Sim, sim_g: Sim):
    n1_g = sim_g.nodes["N1"]
    batches = sorted(sim_g.reclaim_plan)
    batch_desc = "/".join(str(t) for t in batches)
    sat_a = sim_g.satisfied_at.get("A")
    sat_b = sim_g.satisfied_at.get("B")
    print(f"""
{'=' * 76}
结论:为什么"即时收满配额"可能让维护迟迟结束不了
{'=' * 76}
两场仿真需求完全相同,唯一差别是收回与放置策略。

■ 即时收满(策略一)发生了什么:
  1) t=2 一次性夺回 12 CPU 借入配额,N3 瞬间腾空 —— 配额确实"收满"了;
  2) 但腾出的容量在同一个 tick 就被 A/B 排队的新需求(a3,a4,b3,b4)占满;
  3) N1 要排空,必须把 b1,b2 搬到别的节点,而正常节点只剩 N4 上 2 CPU 的碎片,
     连这点碎片也在 t=3 被重新排队的借入任务 c3 占走;
  4) 没有任何机制为"被搬走的进程"保留落点 —— 排水与新需求抢同一批容量,
     谁赢取决于放置顺序,而不是业务重要性;
  5) 于是 N1 永远排不空:维护无法开始,更谈不上结束。剩下的唯一指望是
     某个长任务"恰好"自然结束腾出位置,而长任务的寿命没有上界
     —— 维护完成时间因此失去保证(仿真直到 t={HORIZON - 1},b1,b2 仍困在 N1)。

■ 限时渐进收回 + 迁移预留(策略二)为什么有效:
  1) 收回限速:12 CPU 分 {len(batches)} 批(t={batch_desc})在窗口内收回,
     容量逐步释放,而不是一次抽空;
  2) 迁移预留:只要 N1 上还有保底任务没搬走,就为它们锁定等量空间,
     新需求一律不得动用 —— 落点从"看运气"变成"有保证";
  3) 迁移优先:排水中的任务先于新需求放置;
  4) 结果:N1 在 t={n1_g.drained_at} 排空、t={n1_g.returned_at} 维护结束恢复服务;
     A/B 也都不晚于截止时间 t={sim_g.reclaim_deadline} 拿满保底
     (A 在 t={sat_a},B 在 t={sat_b})。

■ 这正是"限时收回"的设计权衡:
  渐进收回的代价,是保底需求在窗口内逐步满足,而不是瞬间全部到位;
  换来的是"维护必在有界时间内完成"的硬保证。
  即时收满看似对保底方更痛快,却把维护的完成时间押在了运气上
  (本场景若换一种放置顺序或许侥幸排空,但没有预留就永远没有保证)。
""")


def main():
    sim_i = Sim("instant")
    sim_i.run()
    sim_i.report()
    sim_g = Sim("gradual")
    sim_g.run()
    sim_g.report()
    explain(sim_i, sim_g)


if __name__ == "__main__":
    main()
