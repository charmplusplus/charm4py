# Charm4py project agenda

Rewritten 2026-12-22 for the 2.0 line. The 2026-11-06 version (Release 1.2,
the 2021-2024 pull request backlog, a GPU plan based on the Charm++ Ext API)
was overtaken when the thin binding merged as charm4py 2.0 (#316) and
2.0.0b1 was released on 2026-11-25. Move items to GitHub issues as they are
assigned; delete an item here when its issue or pull request closes.

State on 2026-12-22: main is b9df628, pinned to Charm++ recharm d045c9153.
2.0.0b1 is on PyPI and was built against Charm++ v9.0.0-beta1. Charm++
v9.0.0-beta2 was tagged on 2026-12-22; its release candidate is expected
about 2027-01-04 and 9.0.0 a few days later.

## 1. Merge queue

| PR | Author | What | State |
|---|---|---|---|
| #335 | Ritvik | pooled worker greenlet kept its first task's arguments | approved |
| #331 | Advait | `charmrun.start`: options before the program, `++interactive`, usage | in review |
| #332 | Advait | Ctrl-C stops a job that waits for messages | in review; touches the binding |
| #333 | Advait | `auto_test.py` skips tests whose packages are missing (#266) | in review |
| #334 | Advait | docs: pin `charm4py==2.0.0b1`, beta note in the README | in review |

#331, #332 and #333 each add an entry to `test_config.json`, and #331 and
#332 both edit `charmrun/start.py` in different functions; merge them one at
a time and let CI run on the rebased branch.

## 2. Releases

**2.0.0b2.** Conditions:

1. The five pull requests above are merged.
2. The Charm++ pin moves to the tag `v9.0.0-beta2`. Changes in beta2 that
   can reach the binding: checkpoints written by beta1 or earlier do not
   restart (charm #4336, #4449), zero-copy post rules (#4483, #4499, #4508),
   restart fixes (#4475). Check the binding's zero-copy receive path and
   `tests/thin/checkpoint_restart.py` against them.
3. The test suite passes on macOS at 1 and 2 processes, and the Delta GPU
   gate passes (reference: job 24721643, 172 tests).
4. The version string in README.rst, docs/install.rst and docs/migrating.rst
   is bumped (#334 puts `2.0.0b1` in all three), and CHANGES.rst and
   docs/release-notes.rst say that beta1 checkpoints do not restart.

**Charm++ 9.0.0 release candidate.** When the candidate is tagged, pin to it
and run the Delta GPU gate before Charm++ 9.0.0 is tagged, so that a defect
that only charm4py shows can still be fixed in 9.0.0.

**2.0.0.** Conditions:

1. Charm++ 9.0.0 is tagged and charm4py is pinned to that tag.
2. #327 (checkpoint restart epoch) is fixed, or deferred in writing in
   CHANGES.rst as a known limitation, as it is now.
3. The README beta note and the pinned install commands are removed (#334
   marks the note for removal).
4. Wheels for CPython 3.11 to 3.14 on Linux x86_64, Linux arm64 and macOS
   arm64 install and run `hello_world` at `+p1` and `+p2` in clean
   environments.
5. The announcement to users goes out with the Charm++ 9.0 one or right
   after it.

**1.x.** Branch `1.x` has its own CI workflow (#325). No 1.2 release is
planned; fixes go there only on request.

## 3. Open defects and small features

- #327: checkpoint tag can match a stale `_checkpoint_written` after a
  restart (about 1 in 254 per restart that checkpoints at once). Fix: a
  restart epoch saved in the checkpoint.
- #315: liveViz should carry the request in `LiveViz.deposit(request=)`, as
  C++ liveViz does, instead of matching replies by queue position.
- Section delete: there is no API to delete a section; it lives until the
  program exits (listed under known limitations in CHANGES.rst).
- Interactive shell at a real terminal through `charmrun.start` gets no
  input: the job's process group is not the terminal's foreground group
  (described in #331 and #332; not fixed by them).
- macOS CI runners spend about 35 s per job in the CPU topology step (the
  host name lookup); every test pays it. Find the cause or pass
  `+skip_cpu_topology` from `auto_test.py` on those runners.
- Load balancing: charm #4386 (`CkDynSetObjLoad` after an element joined a
  step replaces the load that step reads, under `+LBAsync`) and draft charm
  #4609 (sync for migratable objects that do not call AtSync) both apply,
  because `useAtSync` defaults to False and can differ per element.
- Old issues from 1.x (#19 to #270): triage in one sitting. Close those that
  2.0 made moot (the local message optimization issues #215, #225, #226;
  install failures on old systems #219, #234, #179); keep the feature
  requests that still apply (#36 Jupyter, #177 interoperation with C++
  Charm++, #262 Ray `is_initialized`, #172 Zenodo DOI).

## 4. GPU line

2.0 has device-to-device messaging on Reconverse over LCI: device arrays as
entry-method arguments and persistent device buffers (docs/gpus.rst,
docs/design/SPEC-7-device.md, `tests/thin/device.py`,
`tests/thin/device_persistent.py`, the Jacobi3D and ping-pong examples from
#319).

- #309 (device to device communication) predates this. Check what it asked
  for against what 2.0 has, then close it or restate what is missing.
- Run the Delta GPU gate on a schedule (weekly, and on every pin bump)
  instead of by hand; post the result where a failure is seen.
- GPU-aware load balancing from Python (`+balancer GreedyRefineCentralGPULB`
  with `useAtSync=True`): one verified example and a docs paragraph. Open
  point: a kernel launched after a coroutine resumes may be charged to the
  wrong object.
- Device state in migration: device arrays held by a chare are pickled
  through the host today. Use the device region of the migration stream and
  report the device footprint to the balancer.
- HIP builds (Charm++ defines `CMK_GPU` for HIP since charm #4395): untested
  from charm4py.
- Wheels carry no CUDA. Decide: a `cuda` wheel variant, or source builds as
  the documented path (as now).

## 5. Later design work

- Migratable coroutines (docs/design/SPEC-7-coro.md): `async def` entry
  methods with `@coro(migratable=True)`. Specified, not started.
- More than one PE per process (the GIL and the runtime's PE threads;
  free-threaded CPython 3.13+). Today the binding requires one PE per
  process.
- Ray API on charm4py: decide whether it is a paper target or maintenance.
- Live tools (Advait): appSpector and its CCS client, steering beyond PE 0
  (docs/steer.rst covers what exists), Projections and load data as one
  trace source or two.

## 6. Docs and outreach

- docs/running.rst: Ctrl-C behaviour after #332 (up to 100 ms on an idle
  job, atexit handlers do not run), and the launcher usage after #331.
- Fold the IPDPS 2026 tutorial material into docs/tutorial.rst or link it.
- A citable description of 2.0 (the 2019 paper describes the 1.x design);
  Zenodo DOI (#172).

## 7. People and review

- Reviewer of record: binding and CkDyn (Ritvik, Kale), build and wheels (Ritvik), launcher, live tools and CCS
  (Advait), GPU (Aditya), docs (whoever changes the feature).
- main requires one approving review. Target: a first review within three
  working days, so that beta-fix pull requests do not wait two weeks as
  #331 to #334 did.
