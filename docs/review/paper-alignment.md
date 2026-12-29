# How closely does scalable-gr follow the sweep-sharing paper?

This review compares [scalable-gr at 4fd72e3](https://github.com/PunchShadow/scalable_gr/commit/4fd72e3909ebeeb8c5c7edf062313456d5d6f9a1)
with Sections III and IV of the authors' manuscript of Chiang et al.,
[Scalable GPU-Friendly Parallelization for Sweep-Based Maze Routing](https://doi.org/10.1109/TCAD.2026.3737066)
(pp. 5–12).

**The shared-map routing engine follows the paper's core design.** Nets share
a cost map, owner labels isolate their search regions, and backtracing connects
terminals through their access points. This makes the implementation useful for
measuring the work performed by full-layout sweeps.

**The current experiments cannot isolate the effect of selective rip-up (SR).**
Enabling SR also changes which nets qualify and how much of each route the
router removes. Those differences affect the baseline for evaluating adaptive
net-boundary expansion (ANBE) as well.

The priorities below reflect the impact on reproducing the paper. The
[project design](../superpowers/specs/2026-12-28-scalable-gr-design.md)
prioritizes measurement and replay, which explains some of the deliberate
implementation choices.

| Priority | Finding | Consequence |
|---|---|---|
| High | The sweep-sharing (SS) baseline removes entire routes. | Comparing `ss` with `ss_sr` changes both rip-up scope and selection policy. |
| High | SR excludes connected nets with via overflow alone before scoring. | Those nets account for 73.8–85.8% of the difference in rerouted net counts across the three development designs. |
| High | A candidate's score can rise while it waits in the heap. | Selecting the current maximum at every step changed the number of wire edges and vias removed. |
| Medium | Ordinary batches use a fixed number of sweep rounds. | Seven paths in three saved batches cost more than the minimum within the same search box. |
| Medium | Some ANBE parameters, batch execution order, and evaluation choices are specific to this project. | Comparisons with the paper depend on the experimental setup. |

[Reproduction instructions and diagnostic code](reproduce.md) cover the candidate
counts, selection order, GPU replay, shortest-path checks, and aggregate ratios.

## 1. The SS baseline changes two variables at once

Section IV-A (p. 10) says that SS and GAMER\* process all overflow nets. It also
attributes the quality improvement of SS to edge-based rip-up preserving existing
route segments. Processing every affected net and removing every segment of that
net are separate decisions. The paper gives no complete pseudocode for SS with
SR disabled, but its explanation supports using nonselective edge-level rip-up
as the baseline.

The [experiment matrix](../../tools/sgr/run_matrix.py#L72-L84) sets
`--ripup net` for `ss`, `ss_anbe`, `ss_pad1`, and `ss_pad2`.
The [router](../../src/app/router.cpp#L101-L107) offers two modes.
[Net-level rip-up](../../src/stages/ripup.cpp#L50-L81) clears the entire route.
[Edge-level rip-up](../../src/stages/sr.cpp#L244-L307) enables scoring,
prioritization, and the SR stopping rule together.

In the [four-pin T-shaped example](../../tests/cpp/test_sr.cpp#L154-L170),
only one edge on a side branch overflows. Running both modes on that input
illustrates why counting rerouted nets alone can hide a change in GPU work.

| Mode | Unit wire edges removed | Vias removed | Terminals to connect |
|---|---:|---:|---:|
| Net | 12 | 8 | 4 |
| Edge | 4 | 2 | 2 |

Both modes reroute one net. The edge-level mode preserves the trunk.

**Keep the current whole-net baseline and add a nonselective edge-level mode.**
Have it recursively remove all initially overflowing branches without SR scoring
or early stopping. Compare that mode with SR using the same eligible nets, costs,
and boundaries. Report removed edges, terminals, attachment steps, and runtime
separately.

## 2. Most of the difference in rerouted net counts arises before scoring

[The net-level eligibility check](../../src/core/state.cpp#L117-L132) includes
wire overflow, via overflow, and disconnected nets. [The SR entry condition](../../src/stages/sr.cpp#L249-L255)
skips connected nets without wire overflow. A via can influence
[where recursive rip-up stops](../../src/stages/sr.cpp#L156-L204), but via
overflow alone cannot initiate selection. Section III-A leaves independent via
scoring unspecified. The measurable issue is the difference in eligibility
between the two modes.

The following counts come from the three `weak` snapshots after excluding
`noroute` nets. Each row compares the net-level candidates with the tasks that
still need a connection after edge-level rip-up.

| Design | Net-level candidates | Edge-level tasks | Difference | Connected nets with via overflow alone | Share of difference |
|---|---:|---:|---:|---:|---:|
| ispd18_test5 | 37,826 | 36,464 | 1,362 | 1,169 | 85.8% |
| ispd19_test9 | 716,872 | 658,338 | 58,534 | 43,318 | 74.0% |
| ispd19_test9_metal5 | 712,669 | 655,892 | 56,777 | 41,894 | 73.8% |

For `ispd18_test5`, excluding the 1,169 via-only cases leaves a difference of
193 nets. Even that remainder can include nets that stayed connected after
losing a branch, because [task creation](../../src/stages/sr.cpp#L290-L305)
requires at least two terminals. The [report generator](../../tools/sgr/report_tables.py#L37-L39)
already flags this eligibility difference. The percentages quantify its
contribution to net counts and say nothing about time saved.

**Use the same policy for via overflow in both modes.** Count
initial candidates, nets that lost any routing segment, and nets requiring
reconnection separately.

## 3. SR implements the scoring formula but can miss the current maximum

Section III-A (pp. 6–7) prioritizes high scores and updates residual demand
after each removal. The [parameters](../../src/stages/sr.h#L11-L16) and
[scoring code](../../src/stages/sr.cpp#L35-L135) implement the paper's
`S = R × F × P` formula, target utilization of 0.3, topology coefficients,
feasibility weights of 0.3/0.4/0.3, seven parallel tracks, and two-GCell
detour estimate.

The [priority queue](../../src/stages/sr.cpp#L256-L288) recomputes only the
candidate it pops. It reinserts that candidate if its score has fallen.
Removing a neighboring route can free parallel tracks or perpendicular layers,
raising the score of a candidate still in the heap. Its stored score can then
be too low for the heap to return the current maximum. An
[existing test](../../tests/cpp/test_sr.cpp#L312-L327) covers a falling score.

On `ispd18_test5.z`, a diagnostic evaluated every live candidate with
`scoreOf` before each removal, retaining the original cached 90th percentile
and tie-breaking rules. In **153 of 493 decisions**, another candidate had a
strictly higher score. At decision 41, for example, the router selected net
16831 at 8.31113 while net 38846 scored 8.34632.

| Selection rule | Decisions | Unit wire edges removed | Vias removed | Reconnection tasks |
|---|---:|---:|---:|---:|
| Original heap | 493 | 72,831 | 11,239 | 389 |
| Recompute and select the maximum | 495 | 72,938 | 11,243 | 389 |

The paper leaves score caching unspecified. This example establishes that
the ordering changes the amount of rip-up. It does not establish which
ordering gives better final routes.

**Add a test where a neighboring removal increases the score of a queued candidate.** Use exhaustive rescoring as a reference on small
cases. If the current queue policy is retained for speed, document the
approximation.

## 4. Three rounds reproduce the saved paths, with seven above the minimum cost

Section III-D (p. 9) describes repeated propagation and backtracing from the
lowest-cost target without prescribing a round count. The
[CLI defaults to five rounds](../../src/app/router.h#L22-L29), and the
[frozen experiment uses three](../../tools/sgr/frozen.json#L2-L4).
[Ordinary batches](../../src/gpu/engine.cu#L329-L335) use that fixed count.
Only an exclusive full-layout retry checks for convergence, subject to a
[64-round cap](../../src/gpu/engine.h#L61-L63). A high-cost path that connects
the net does not trigger a [retry](../../src/app/router.cpp#L347-L362).

The largest saved `full` batch from each development design passed both
`--verify` and `--check-cpu`. Both checks use the recorded round count.
An independent multi-source Dijkstra search then measured the minimum cost
to any unconnected terminal using the same source cells, search box,
wire costs, and via costs at each step.

| Design | Batch ID | Recorded paths | Paths above minimum cost |
|---|---:|---:|---:|
| ispd18_test5 | 559 | 433 | 0 |
| ispd19_test9 | 1290 | 4,637 | 3 |
| ispd19_test9_metal5 | 1107 | 7,257 | 4 |
| **Total** | | **12,327** | **7** |

For the first attachment of net 689075 in batch 1107, the recorded path had a cost of
**235,058,158**. Dijkstra found a path costing 3,437,004 to the same access
point. Allowing any eligible target access point lowered the minimum to
**3,277,001**. One additional CPU sweep round reached that minimum.

These are internal costs for a single attachment. They do not measure the
quality of the complete routing solution. The three largest batches are a
selected sample, so the observed frequency cannot be extrapolated to all batches.

**Keep this case as a regression test for sensitivity to the round count.** Compare three, four, and five rounds with convergence, measuring
both the cost of reachable paths and the additional runtime.

## 5. Other mechanisms and experimental conditions

### Connectivity and search boundaries

- **Connected components (Section III-A).** [Recursive removal](../../src/stages/sr.cpp#L156-L180)
  stops at a pin or at a node with at least two remaining non-overflowing edges.
  The paper uses breadth-first search for connectivity. The implementation uses
  [union-find](../../src/core/route_graph.cpp#L94-L126). The code joins all
  access points of a pin and exposes [every cell in each preserved component](../../src/stages/ripup.cpp#L84-L101)
  as an access point. It also removes [vias within a pin](../../src/stages/sr.cpp#L183-L199)
  on affected nets, an additional project rule.
- **ANBE (Section III-B(a)).** [Directional RUDY](../../src/stages/rudy.cpp#L24-L65),
  [per-side severity and percentile expansion](../../src/stages/anbe.cpp#L258-L309),
  the 90th-percentile utilization, two-cell side strips, ρ⋆ = 3, and κ = 8
  follow the paper's structure. The project chooses the [P90/P95/P99 thresholds](../../src/stages/anbe.h#L16-L25),
  layer weights, and escape calculation. The [denominator of ρ](../../src/stages/anbe.cpp#L238-L255)
  models removing the entire original net in isolation, even when SR preserves
  some branches. The paper leaves the exact definition of ρ open.
- **Batching (Section III-B(b–c)).** [Decreasing expanded area and first-fit packing](../../src/stages/batching.cpp#L87-L109)
  implement the greedy disjointness rule. Costs stay fixed within each batch.
  The router [executes batches in reverse order by default](../../src/app/router.cpp#L131-L154).
  The paper specifies construction order and leaves execution direction open.
  The [five-round experiments](../report/tuning-log.md#L59-L81) show that
  execution direction affects the results.
- **Map sharing (Sections III-C–D).** The engine shares [distance and predecessor arrays](../../src/gpu/engine.cu#L46-L58)
  across a batch. [Two orientations of the owner map](../../src/gpu/engine.cu#L142-L164)
  represent the same XY regions on every layer. [Segmented sweeps](../../src/gpu/sweep_kernels.cu#L133-L197)
  stop propagation at owner changes. [Target selection and backtracing](../../src/gpu/attach_kernels.cu#L34-L106)
  add each new path and its terminal to the source set.

### Experimental comparability

Section IV uses CUGR 2.0 L-shaped initial routes, GAMER\*, the official ISPD24
evaluator, an RTX A6000, and Nsight Systems. The project uses Xplace/GGR's
`blind` initial routes, Xplace GAMER, an RTX 4090, and a
[custom score](../../tools/sgr/evaluate.py#L157-L195). The
[launch and memory counters](../../tools/sgr/report_tables.py#L30-L36) also
cover different stages across routers. These differences limit direct
comparisons with Tables II, IV, and V.

The existing `final` experiment's `comparison.csv` gives the following arithmetic
means of per-design `full / ss` ratios across 12 `weak` designs. Each runtime
uses the median of five timed runs. The paper reports the corresponding ratios
in Section IV-C and Figure 9.

| Metric | Project | Paper |
|---|---:|---:|
| Rerouted net count | 0.896 | 0.58 |
| Rip-up and reroute time | 1.044 | 0.86 |

This review reused the existing 12-design results and ran the focused checks
above. It did not rerun the full experiment matrix. To isolate the cause of
the differences, first align the SS baseline and net eligibility, then vary
the selection policy, boundaries, and round count one at a time.
