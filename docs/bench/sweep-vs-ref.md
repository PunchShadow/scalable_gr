# Sweep kernel against the reference kernel

`sweep_ratio = (sweep_h_ms + sweep_v_ms) / ref_ms`; the target is at most 4.0.

## Method

- Batches: the largest of `route --ripup net --boundary pad=0 --dump-batch largest` from
  `work/snap/<design>.weak.snap`. RTX 4090 (GPU 1), no other compute process, 28 December 2026.
- `scalable-gr bench --dump F --repeat 50 --gpu 1`: the kernels take turns. Each launch starts from
  the same state (after the reset and the first via step of the batch, restored from a copy on the
  device, untimed) and is timed as launch + `cudaDeviceSynchronize`. 5 unreported warm-up
  repetitions come on top of the 50; the figures are medians.
- Reference kernel (`src/gpu/ref_kernel.cu`): for every cell inside the layout on the wire layers it
  reads `owner` (4 bytes), `dist` (4) and `prefix` (8) once and stores `dist` (4, the same value)
  once. No cell depends on another. The compiled code was checked to contain these loads in full.
- It shares arrays, blocks (one per row and layer), threads (256) and cells per thread with the
  sweep kernel (`src/gpu/rows.h`). It is launched for the H and the V layers separately, as the two
  sweeps are; `ref_ms` is the sum of the two medians.

## Results

| design | N | kernel version | ref_ms | sweep_h_ms | sweep_v_ms | sweep_ratio | cells_per_s | commit |
|---|---|---|---|---|---|---|---|---|
| ispd18_test5 | 640 | original | 0.0663 | 0.0870 | 0.0778 | 2.48 | 1.84e10 | 1737482 (a) |
| ispd19_test9 | 1440 | original | 0.3648 | 0.2923 | 0.3006 | 1.63 | 2.59e10 | 1737482 (a) |
| ispd19_test9_metal5 | 1440 | original | 0.2197 | 0.1784 | 0.1850 | 1.65 | 2.11e10 | 1737482 (a) |
| ispd18_test5 | 640 | shared geometry, first form | 0.0653 | 0.0876 | 0.0790 | 2.55 | 1.82e10 | 57d1cfc |
| ispd19_test9 | 1440 | shared geometry, first form | 0.3648 | 0.3070 | 0.3244 | 1.73 | 2.43e10 | 57d1cfc |
| ispd19_test9_metal5 | 1440 | shared geometry, first form | 0.2195 | 0.1900 | 0.2009 | 1.78 | 1.96e10 | 57d1cfc |
| ispd18_test5 | 640 | shared geometry, final | 0.0647 | 0.0865 | 0.0770 | 2.53 | 1.86e10 | d62e483 |
| ispd19_test9 | 1440 | shared geometry, final | 0.3652 | 0.2924 | 0.3010 | 1.62 | 2.58e10 | d62e483 |
| ispd19_test9_metal5 | 1440 | shared geometry, final | 0.2202 | 0.1788 | 0.1848 | 1.65 | 2.11e10 | d62e483 |

(a) That commit has no `bench`: its sweep kernel source was compiled into the program of 57d1cfc.

57d1cfc only moved code, but made the sweep 5-8 % slower on the two larger grids; d62e483 undoes
that. The sweep kernel was not tuned, since the target was met from the start. No version changed
a stored `dist` hash or path.

The rows above use the largest batch of `--ripup net --boundary pad=0`. On the largest batch of the
full method (`--ripup edge --boundary anbe`, `rounds` 5) the ratio is 2.59 for ispd18_test5 (batch
559) and 2.07 for ispd19_test9 (batch 1290). Both are below the target. They were measured in the
review of this benchmark with the committed `bench` command; only the ratios were recorded, so there
are no kernel times to list. The dumps with these batch numbers are
`work/runs/task16/ispd18_test5/batch_rr1_b559.dump` and
`work/runs/task16/ispd19_test9/batch_rr1_b1290.dump`; `scalable-gr bench --dump F --repeat 50 --gpu 1
--out J.json` repeats the measurement. The ratio depends on the batch as well as on the state it
starts from.

Memory: no array was added for speed. `peak_gpu_bytes` of a full run (`--ripup edge --boundary
anbe`) is 205520896 on ispd18_test5 and 926941184 on ispd19_test9, both at 1737482 and at d62e483.
`bench` itself holds one more copy of `dist` and `prev`.

## How to read the ratio

- The reference is not a lower bound of the sweep's memory traffic: it stores into every cell and
  reads `dist` everywhere, whereas the sweep stores only improvements and skips `dist` in cells
  without an owner. A scratch variant of the reference that never stores is 5-6 % faster.
- The sweep's time depends on the state it starts from. The slowest of the start states tried
  (after 0, 1, 2 and 4 rounds) was that after one round. Against the reference without stores the
  ratios there are 2.92 (ispd18_test5), 2.56 (ispd19_test9) and 2.37 (ispd19_test9_metal5). Neither
  scratch variant is in the repository.
- The ratio says nothing about the via kernel, which has no reference here. One via step takes
  0.120, 0.738 and 0.258 ms on the three designs, against 0.163, 0.593 and 0.364 ms for the two
  sweeps together: on ispd19_test9 it is the larger part of a round.

## Conclusion

The 4.0 target is met on all three development designs: 2.53 on ispd18_test5, 1.62 on ispd19_test9
and 1.65 on ispd19_test9_metal5, without tuning. The sweep times can serve as a fair baseline
rather than only as an upper bound; this does not extend to the via steps.
