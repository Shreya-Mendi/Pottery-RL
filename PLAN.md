# pottery-rl plan

Approved by Shreya on 2026-12-24. Claude works through it in order and adjusts when something unexpected happens.
Every change goes in the log at the bottom with its reason. The rules in "Fixed before results" do not change after a result is seen.

## Question

**Do expert potters' in-between shapes teach a robot to shape clay better than steps a machine makes up?**

1. Why might they work? How much safety margin do experts leave before collapse, and when in the throw do they spend it? Do the three communities differ?
2. Do they still work when the clay is weaker than in training?
3. Does the pattern, turned into a rule for choosing steps, protect a springy material that tears better than one straight pull?

Not claimed as new: sensing that failure is near, asking for help, adapting to unknown material. Handover is an optional extra.

## The comparison

Same start, same final shape. Routes b, c and d also have the same number of steps.

| Route | Tests |
|---|---|
| a. Straight to the final shape | Do steps help at all? |
| b. Evenly spaced steps | Is it just having steps? |
| c. Steps planned for lowest stress | Is it just mechanics? |
| d. Real potters' steps | Do experts know something extra? |

## Fixed before results

- **Main scores:** collapse rate, and outline error in cm (symmetric mean distance) on pots that finish. Always reported together, so a route cannot look good by dropping its hard pots.
- **Success:** outline error within the tolerance set by each potter's own repeat trials (computed in step 4, before any route is run).
- **Split:** by potter. Test potters are used once, in step 8.
- **Unit for uncertainty:** the potter, not the move. Routes are compared on the same throws, with 95% bootstrap intervals over potters.
- **Seeds:** 3 per trained policy, all reported.
- **A null result is a result.** If route d does not beat b and c, the write-up says so.

## Clay

From Gandon et al. 2011, J. Archaeol. Sci. 38:1080.

| Property | Value | Source |
|---|---|---|
| Stress at onset of permanent deformation | 18 kPa +/- 15% (Von Mises) | measured there |
| Density | 1.95 g/cm3 | measured there |
| Young's modulus | 3.0 MPa | literature value used there |
| Poisson's ratio | 0.3 | literature value used there |
| Wall thickness at four levels | their Table 2, by form and mass | measured on finished French pots |

Wall thickness during a throw is estimated, because the dataset only has outer outlines.

## Steps

| Step | What | Who | Gate |
|---|---|---|---|
| 0-2 | Setup, physics check, dataset | done | |
| 3 | Fix the clay. Compare own-weight stress of the eight finished pots with their Figure 6, then rerun the 40 moves and 8 throws at 15, 18 and 21 kPa, with a fixed wheel and with one that slows as pots widen | Claude | Peak stress matches Figure 6 in size and order. If not, stop and fix |
| 4 | Stress along every real route, by form and community. Success tolerance from repeats. No training | Claude; Shreya interprets | Question 1 has an answer |
| 5 | Scripted controller follows all four routes | Claude | We know whether routes differ without learning |
| 6 | Speed: NVIDIA GPU with MuJoCo Warp, or a simplified ring model checked against MuJoCo | Claude; Shreya checks Duke access | Training is affordable |
| 7 | CEM planner, then PPO on each route, 3 seeds | Shreya writes the reward and cost | Learning levels off |
| 8 | All routes on held-out potters | Claude | Results have intervals |
| 9 | Repeat at strengths not used in training | Claude | Question 2 has an answer |
| 10 | Step rule vs one straight pull on a springy flap with a tear limit we set | Shreya designs the rule | Any result counts |
| 11 | Five worst failures, demo, README | both | Every number traces to a file |

## What Claude does without asking, and what it asks about

Goes ahead: local code, local runs, analysis, fixes, and reordering steps when a result calls for it.
Reports at the end of every step, with numbers.

Asks first: downloads and installs, anything on a GPU or cloud account, anything that costs money, commits, pushes and posts,
dropping or changing a research question, and opening the test potters before step 8.

Leaves for Shreya: the PPO reward, the CEM cost, and the step rule in step 10.

## Known risks

- Routes may not differ at step 5. Then we look at why before paying for training.
- Potters' steps suit human hands; the robot has two round fingertips.
- The tissue tear limit is ours, so step 10 tests an idea, not surgical safety.
- The 2011 paper's stress is for still pots under their own weight, with no spin and no fingers.

## Log

- 2026-12-24: plan approved. Steps became the headline and handover became optional, because handover is well covered by prior work.
- 2026-12-24, step 3: stress is read more than 2 mm above the pot's floor, because the glued bottom corner has no finite answer (its
  stress keeps growing as the mesh gets finer). This rule was chosen after comparing five on the eight thrown pots of Figure 6, so those
  pots cannot also prove it. Second test, set before running it: the same rule on the eight *model* shapes (their Table 1 stresses).
  Pass = rank correlation at least 0.9 and median error at most 25%.
- 2026-12-24, step 3: Figure 6 gate passed. Model shapes, walls thinned to the right clay mass: rank correlation 0.95, median error 11%.
  Exception: the two model vases, which no potter threw at that shape, come out 39-46% too high (up to 96% with the walls as printed).
  `data/outputs/03a_figure6.json`.
- 2026-12-24, step 3: Table 2 walls hold 18-44% more clay than the potters were given, so walls keep the table's bottom/middle/top ratio
  and are thinned to the right mass. The same ratio is used for shapes during a throw, which is an assumption.
- 2026-12-24, step 3: MuJoCo warns that an internal solve does not fully converge. The earlier recheck had the same warning. One press on
  four pots moved the shape by at most 0.09 mm and the force by up to 6% against a much tighter solver. Whether it decides collapses is
  being tested on move 2557; if it does, the full run is redone with the tighter solver.
- 2026-12-24, step 3: the slowing wheel (150 rpm up to 6 cm radius, then constant surface speed) is our choice. The paper on potters'
  wheels only gives a general 50-150 rpm range.
- 2026-12-24, step 3: the strict solver collapses move 2557 at nearly the same point (47 s against 53 s of simulated time), so the solver
  warning does not explain that collapse. One move only; more collapses to be checked from the final run.
- 2026-12-24, step 3: first full run stopped after 3 throws (kept in `data/outputs/superseded/`). Using the finished pot's wall pattern on
  half-made shapes gave jagged walls that broke the small sphere on its first move. The pattern now fades in as the wall thins.
- 2026-12-24, step 3: the scripted fingers left pots short of the potters' shapes. Fix: fingers five times stiffer, every pull replanned from
  the clay's actual shape, pinch 10% tighter than the target wall. On the small cylinder's second move: 8.7 cm of 11.2, was 6.4; error
  0.37 cm, was 0.80. Tuned on the first two moves of two training throws.
- 2026-12-24, step 3: that follower is slow (about 13 minutes for two moves of a small pot), so the rerun is cut from 288 runs to 48: the measured
  clay strength with the slowing wheel. Other strengths move to step 9. Step 6 (speed) now has to come before step 5.
- 2026-12-24, step 3: six worker processes from the stopped run kept going in the background for 55 minutes, so every timing taken in that
  window (including the 13 minutes above) is too slow, by roughly half. Results are unaffected; only speed was.
- 2026-12-24, step 3: the 48-run check was stopped after 17 single moves: 5 finished, against 14 for the earlier setup on the same moves.
  Finger stiffness was the cause. On six moves, stiff fingers (1e5 N/m) finished 0 of 12 and normal ones (2e4 N/m) 12 of 12, with or
  without the 10% tighter pinch (`data/outputs/03c_fingers.json`). Back to normal fingers. The improvement logged above came from two easy
  early throws and did not hold up.
- 2026-12-24, step 3: being tested now: a pinch that tightens only when a pull stops making progress, on early and late moves together.
  No long run starts until this passes on both.
- 2026-12-24, step 3: tightening the pinch when a pull stalls is dropped. On eight cases (first two moves of four 0.75 kg throws, plus
  moves 295, 3025, 2557, 65) it collapsed 2 (295 and 2557); the fixed 0.9 pinch collapsed none. One run per case, on Shreya's Mac.
- 2026-12-24, step 3: pots were left short because the stop rule quit too early (Shreya's catch). It watched outline error only, which barely
  moves while a pot grows about 1.5 mm a pull. With no early stop, the second move of the four small throws, started from the potter's real
  shape, ended within 0.15 cm of the target outline in 5-45 pulls with no collapse. Height gained now counts as progress and the cap is 60
  pulls, was 20. Being tested on ten early and late cases (`scripts/03d_stop_rule_check.py`); the pass mark is in that file.
- 2026-12-24, step 3: the stop-rule fix FAILS its pass mark. With both first moves played in a row, the bowl ends 0.66 cm off and the vase
  1.64 cm off (limit 0.2); no collapse. The fix works from a real outline but not after the robot's own first move. Likely cause, not yet
  tested: potters often narrow the base (36% of first moves and 31% of third moves by more than 0.3 cm), and our clay is glued to the wheel
  there. In those two throws the base goes 6.1 to 4.9 cm and 7.5 to 6.8 cm.
- 2026-12-24, step 3: full ten-case result: 7 of 10 meet the pass mark, no collapse. All six late moves and the sphere pass; the bowl (0.66 cm),
  vase (1.64) and cylinder (1.06) fail (`data/outputs/03d_stop_rule.jsonl`).
- 2026-12-24, step 3: the glued base is not the main cause. Asking the first move to keep the base at its start width raised the vase and bowl by
  only 0.1 cm in 12 pulls. Asking for bigger steps did more: 16 mm / 0.6 a pull instead of 4 mm / 0.15 cut the first-move error after
  six pulls from 0.94 to 0.53 (bowl), 0.92 to 0.42 (vase) and 0.86 to 0.34 cm (cylinder), no collapse. The fingers reached their 200 N limit on
  the first pull of the vase and cylinder. Bigger steps are not adopted yet: both moves in a row, then the ten cases, come first.
- 2026-12-24: Shreya: only fixes that are tested to work get pushed.
- 2026-12-24, step 3: bigger steps with both moves in a row: bowl 0.35, vase 0.59, cylinder 0.38 cm off (limit 0.2), no collapse. Holding the base at its
  start width gave 0.18, 0.64 and 0.30 against that easier target. The bowl's rim was 2.5 mm thick where about 8 was wanted, so outline error alone can
  hide a ruined wall. Added to the pass mark, before the next ten-case run: no wall level thinner than half its target.
- 2026-12-24, step 3: likely main cause: the fingers start 19-22 mm up. In the three failing pots 46-58% of the clay starts below that height and the
  next real shape has 33-43% there, so the clay to be lifted is never touched (the sphere, which passes: 40% and 34%). Letting the outer finger start 4 mm
  up (`low` in Pot.trace, off by default) cut the first-move error after five big pulls from 0.36 to 0.24 (cylinder), 0.43 to 0.28 (vase) and 0.56 to
  0.46 cm (bowl). It did not help the bowl's thin rim (3 mm). Two-move runs are next.
- 2026-12-24, step 3: with bigger steps and the low start, both moves in a row: cylinder 0.15, vase 0.16, bowl 0.22 cm off (limit 0.2), no collapse.
- 2026-12-24, step 3: correction: the bowl's 3 mm rim logged above was mostly a measuring error. The rim is tilted (inner edge 6 mm higher) and matching
  points were compared. Its true thickness was 6.6 mm after six pulls. The wall check now measures across the wall at one height (`Pot.wall_now`).
- 2026-12-24, step 3: bigger steps and the low start FAIL the ten cases: 5 pass, 4 collapse (sphere's first move, 295, 3025, 2008), bowl 0.22 cm off
  (`data/outputs/03e_big_low.jsonl`). They suit thick squat pots and break thinner ones. Next: start gentle, double the step only when a pull
  achieves under 30% of what it asked, and press the foot only while more clay sits low than the target has there. These rules are now tuned on
  the ten cases, so the 48-run check, not the ten, is the fair test of them.
- 2026-12-24, step 3: the adaptive version passes 9 of 10 with no collapse (`data/outputs/03f_adapt.jsonl`). The bowl ends 0.209 cm off against 0.2,
  so the set FAILS. The limit stays as it was. Nothing is pushed.
- 2026-12-24, step 3: Shreya chose to let the base narrow. The glue alone puts about 0.7-1.7 mm on the bowl's error. After each pull the foot moves in to
  the radius of the wall just above it, never out, and the clay it gives up goes to the inside of the wall (`Pot.narrow_foot`). This is a rule, not
  simulated sliding, and the write-up has to say so. Same ten cases and pass mark (`data/outputs/03g_foot.jsonl`).
- 2026-12-24, step 3: with the narrowing base all ten cases PASS (`data/outputs/03g_foot.jsonl`): bowl 0.17, vase 0.17, cylinder 0.14, sphere 0.15 cm off,
  no collapse, no wall under 0.7 of its target. Pots still end shorter than the potters' (vase 8.2 of 10.0 cm). The ten were tuned on.
- 2026-12-24, step 3: 48-run check starts with these settings (`scripts/03b_real_clay.py`). It contains the six late moves and four small throws tuned on, so
  it is judged on the other 34 moves and four 2.25 kg throws. Pass mark, set before running: at most 3 of the 34 moves collapse, and the median error
  of the 34 is at most 0.2 cm. The four throws are reported, with no pass mark. If it fails, stop and fix before step 4.
- Numbers logged above for one-off probes (glued base, step sizes, low start) came from throwaway scripts that are not in the repo.
- 2026-12-24, step 3: the 48-run check hit a 2-hour limit after the large vase (0.97 cm off) and large sphere (0.45 cm off), both without collapse, and before any
  of the 34 moves with the pass mark. Restarted with single moves first; settings and pass mark unchanged. Throws now carry on from their last finished move
  (tested: a throw interrupted after move 1 ends the same as one that ran straight through).
- 2026-12-24, step 6: Shreya reports the Colab GPU does not work. From reading its source, MuJoCo Warp 4.0.0 has code for solid clay that yields; not run yet. The newest
  standard Warp needs NVIDIA driver 580+ and a Turing or newer GPU (a T4 counts, a P100 does not). Older drivers need the "+cu12" build.
- 2026-12-24, step 6: MuJoCo Warp runs our clay, tested on a CPU only (move 2145, first pull). In 4.0.0 with our 100 solver iterations it blew up at 0.98 s, once
  the fingers pressed hard; about 200 iterations carried it past that point. In 4.2.0 with 300 iterations it finished the whole pull, never more than 0.26 mm from MuJoCo 4.2.0 when compared
  every 0.2 s (`data/outputs/06_warp_vs_mujoco_cpu.txt`). GPU speed is not known yet: `scripts/06_gpu_check.ipynb` measures it on Kaggle.
- 2026-12-24, step 6: plain MuJoCo 4.2.0 ran 1.5-1.9 times faster than 4.0.0 side by side, with outline errors within 0.001 cm (moves 2145 and 3025, up to two pulls). Not adopted
  yet: the 48-run check stays on 4.0.0, and a switch needs the ten cases to pass again.
- 2026-12-24, step 3: the 34 untuned moves PASS, right at the limit: 3 collapsed (3 allowed: moves 689, 2557, 3201) and the median error is 0.14 cm (0.2 allowed).
  The mean is 0.23 cm and 7 of 34 end more than 0.2 cm off. One collapse (689) and one large vase move (3341) are far off, 2.07 and 0.92 cm.
  `data/outputs/03b_real_clay.jsonl`. The remaining throws are still running.
- 2026-12-24, step 4 starts. Fixed before computing any stress (`scripts/04_stress_routes.py`), training potters only:
  Stress = peak Von Mises under the pot's own weight, as in step 3. Used share = stress / 18 kPa. The wall follows the finished-pot ratio, fading to even
  where the wall is still twice as thick. Checked against an even wall, the ratio with no fade, and a spinning wheel (150 rpm, slowing past 6 cm).
  Fingers are left out, so this is the margin of the standing pot, not of the pull.
  Timing: used share against step / last step, and how much of the rise from first to highest falls in the last third of the steps (even spending = 1/3).
  Communities: average each potter over the eight pot types first, then compare the 12 potters with an exact permutation test.
  Tolerance for a potter, form and mass: the median outline error between pairs of that potter's own finished repeats.
  Added, because it previews the headline: the same stress along evenly spaced steps (route b) between the same start and end, in-between shapes only.
- 2026-12-24, step 3: the 48-run check hit its 2-hour limit a second time, with all 40 moves and two throws done. Restarted for the last six throws, which have no pass mark.
- 2026-12-24, step 4 result (`04_report.json`, `04_bump_check.json`, `04_stress.png`), 475 throws, 12 training potters, standing pot only:
  Margin: a throw's highest stress averages 39% of the clay's limit (95% interval 36-42%), so about 60% is left. With an even wall it is 50%, with the unfaded ratio 35%.
  By form it runs from 23% (small cylinder) to 60% (large vase). Two of 475 throws go over 100%, which cannot be right for pots that stood, so the assumed wall is wrong there.
  Timing: little is spent in the first quarter, most between 30% and 80% of the steps, and the peak comes at 73% on average. The last third holds 25% of the rise
  (interval 18-32%; even spending = 33%), so experts do not save the risk for the end.
  Communities: no clear difference with the main wall (p 0.06-0.64). With other walls some gaps fall under 0.05, but which ones depends on the wall, and it is 6, 3 and 3 potters.
  Against evenly spaced steps: potters' in-between shapes carry MORE stress, by 6.1 points at the highest (4.5-7.6), in 12 of 12 potters, with every wall and with spin.
  Smoothing out tracing bumps (added after seeing this, one trial per cell) shrinks it from 4.9 to 3.6 points (2.4-4.8), still 12 of 12. They go tall early (15.2 against 11.3 cm at the halfway step) and shape later.
  So if potters' steps help the robot, lower own-weight stress is not why. Finger load is not covered here; step 5 tests it.
  Success tolerance: median 0.36 cm, from 0.12 to 1.02 by potter, form and mass (`04_tolerance.csv`).
- 2026-12-24, step 5, route c fixed before it was built or run. Shreya chose its step limit: no step may be bigger (outline error) than the biggest step the potter took in that
  same throw. Same number of steps as the potter. The planner may move radius and height at different rates between the first and last outline. Among those routes it takes the
  one whose in-between shapes have the lowest highest own-weight stress, and among equals the one with the most even steps. So "lowest stress" means lowest within that family.
- 2026-12-24, step 5: the four routes are built (`src/wheel/routes.py`) and checked on nine training throws (`scripts/05_route_check.py`, `data/outputs/05_route_check.txt`): same
  number of steps in b, c and d, no planned step over the cap, and the cap is never below the even step in all 475 throws. The planned route's peak is below the even route's in
  9 of 9 and below the potter's in 8 of 9. The exception (large sphere, 0.31 against 0.25) shows potters use shapes outside the planner's family.
  Warning noted before any run: route c keeps the pot low and leaves one big jump to the end (large vase: 6.4 to 15.7 cm). Own-weight stress does not see how hard that jump is.
- 2026-12-24, step 6: first GPU run (Kaggle, T4, driver 580.178.04, `data/outputs/06_gpu_kaggle_t4.txt`). The full pull finished, at most 0.38 mm from MuJoCo. Under hard contact: 14, 182, 496, 671 and
  745 steps/s in total for 1, 16, 64, 256 and 1,024 pots, or 0.4, 5.1, 13.9, 18.7 and 20.8 times one Kaggle CPU core. One full throw takes about 80 pulls of 3,500 steps, so 30 free hours on
  both T4s give very roughly 500 full throws a week. Enough for step 5's scripted runs, far too few to train 12 policies. Training needs the simplified ring model (step 6's other option).
- 2026-12-24, step 6, ring model (Shreya: build it). Fixed before any of its data was made: MuJoCo makes random pulls (`scripts/06_ring_data.py`): a real training outline, a target one to
  three steps on, pull size 1-8 times the gentle step, pinch gap 0.6-1.1, low start on or off, up to three pulls in a row. The rough ones are there so that it sees collapses.
  Its constants are fitted on 9 training potters and judged on 3 others, one per community, drawn by seed. Pass mark, on those 3 potters' pulls that finish in MuJoCo: median outline difference
  at most 0.05 cm and at most a third of how far a pull really moves the outline; median height difference at most 0.1 cm. On all their pulls: balanced accuracy for collapse at least 0.75.
  And at least 100 times faster than MuJoCo on one core. If it fails, it is not used for training.
- 2026-12-24, step 6, ring model so far, looking only at the fitting potters (31 jobs, 45 pulls that held): a first version with plain springs missed badly. MuJoCo's clay ignores the first
  millimetres of a push, moves as one piece along its height, and gets lower when it opens. Rebuilt on those three facts. Leaving out one fitting potter at a time: outline 0.073 cm (needs 0.05),
  height 0.113 cm (needs 0.1), collapse accuracy about 0.81 (needs 0.75). Not good enough yet. The three judging potters have not been looked at.
  The data stops at 120 jobs instead of 240 for time (decided before judging). The model is judged once, on all judging-potter pulls in jobs 0-119.
- 2026-12-24, step 3: two more throws without a pass mark: small cylinder finished (0.16 cm off, 16.1 of 18.5 cm tall); small sphere collapsed on its fifth of eight moves.
- 2026-12-25, step 6, ring model at 106 of 120 jobs, fitting potters only (176 pulls that held, one potter left out at a time): outline 0.055 cm, height 0.066 cm. A pull moves the outline
  0.118 cm (median), so the "at most a third" half of the pass mark asks for about 0.039 cm, stricter than 0.05. Tried and dropped: letting each push carry the wall above it up the climb
  (0.065 cm, worse). Adding a small learned correction to the sideways movement, trained on the same pulls: 0.044 cm, height 0.078 cm; with half the pulls it gets 0.049-0.054 cm, so more pulls help.
  Collapse accuracy 0.70 with 24 collapses, below the 0.75 needed. So, before any judging: jobs 120-279 add pulls from fitting potters only. The judging set stays jobs 0-119, judged once.
- 2026-12-25, step 6: the collapse rule now also sees how wide the base is and which way the push goes (narrow bases collapse more). Fitting potters, one left out at a time, 25 collapses in 201 pulls:
  accuracy 0.75 with the learned correction, 0.78 without. That is on the line, with few collapses, so it could fall either way on the judging potters.
- 2026-12-25, step 6, ring model with all of jobs 0-279 (fitting potters only, 501 pulls, 64 collapses, one potter left out at a time): same recipe 0.046 cm against 0.040 needed, so not judged yet.
  MuJoCo repeats a pull to 0.001 cm (20 pulls, clay turned a third of a mesh cell), so what is left is the model's own error, not noise. Before any judging: jobs 280-559 add more fitting-potter
  pulls, and the learned correction gets bigger, sees the target's slope and the ring's neighbours, and also corrects height. The pass mark and the judging set (jobs 0-119, judged once) stay the same.
- 2026-12-25, step 6, ring model recipe fixed, before the extra pulls are in and before judging: physics, then a learned sideways correction (half ridge on 1,200 random features, half the mean of
  four small nets, both fitted to the mean distance the pass mark uses), then a learned correction of radius and height at each ring, and a collapse rule with 17 plain inputs. Fitting potters, one
  left out at a time, 501 pulls: outline 0.037 cm (0.040 needed), height 0.067 cm, collapse accuracy 0.85. About 25 variants were compared this way, so these are slightly optimistic. Five net sizes
  and inputs gave the same (0.036-0.037), so the simplest was kept. 1.4 ms per pull.
- 2026-12-25, step 6, ring model with all of jobs 0-559 (fitting potters, one left out at a time, 1,001 pulls, 132 collapses), logged before judging: outline 0.035 cm (0.036 needed, a third of the 0.108 cm a pull moves),
  height 0.066 cm, collapse accuracy 0.86. By potter the outline runs from 0.029 to 0.047 cm; five of nine are under a third of their own movement, four are over (French1, Multani6, Prajapati1, Prajapati4). Recipe unchanged. Judged next, once.
- 2026-12-25, step 6, ring model judged once on the three unseen potters (31 pots, 71 pulls, 12 collapses): PASS (`data/outputs/06_ring_fit.json`). Outline 0.038 cm (0.049 allowed, a third of the 0.148 cm a pull moves
  there), height 0.060 cm (0.1 allowed), collapse accuracy 0.91 (0.75 needed), about 38,000 times faster than MuJoCo per pull in a batch of 1,001 on one core and about 17,000 times one pull at a time.
  Looked at after judging, nothing changed because of it: each of the three potters is under the outline mark alone (0.036-0.048 cm). Resampling pots gives 0.031-0.050 cm, and 94% of resamples pass, so the pass is
  clear but not by a wide margin. It caught all 12 collapses, 8 of them from one potter, and called a collapse on 11 of the 59 pulls that held (19%), so training on it will be too careful.
  Fed its own output for three pulls (19 pots that held), the error stayed at 0.06, 0.07 and 0.06 cm. Whole throws take about 80 pulls and are not tested yet: that comes before training, against MuJoCo throws.
- 2026-12-25, step 3: the last small throw is done: small vase 0.36 cm off, 9.4 of 11.9 cm tall, no collapse. The large bowl and large cylinder carry on (stopped once more at the 2-hour limit, state kept).
- 2026-12-25, step 6, ring model over many pulls. Fixed before running it: the step 3 script, same starts and settings, drives the ring model instead of MuJoCo on step 3's 40 moves and its finished throws
  (`scripts/06_ring_throws.py`). None of these runs was used to fit it, though some come from potters it was fitted on. Pass mark, on runs that hold in MuJoCo:
  1. at least 90% also hold in the ring model; 2. moves: median outline difference between the two end shapes at most 0.15 cm; 3. throws: median at most 0.18 cm (half the 0.36 cm success tolerance);
  4. on moves of five or more pulls and on throws, the ring model's end shape is closer to MuJoCo's than the target shape is (median), or it adds nothing over assuming the script succeeds.
  MuJoCo has only four collapses here, so catching those is reported without a mark. If it fails and is changed because of these runs, it needs new MuJoCo throws to pass on.
- 2026-12-25, step 6, ring model over many pulls: FAIL (`data/outputs/06_ring_throws.json`, 40 moves and 6 throws). 79% of the runs that hold in MuJoCo hold in the ring model (90% needed). Of the five throws that hold, it
  collapses four and ends the fifth 1.93 cm away (0.18 allowed). Moves alone are fine: 0.04 cm apart, and on the longer runs 0.09 cm against 0.15 for the target. All 4 MuJoCo collapses are caught.
  So the single-pull pass on 25 December does not carry over to whole throws, and the model is not used for training yet. From here these runs are for finding the fault; a fixed model needs new MuJoCo throws to pass on.
- 2026-12-25, step 6, why it fails: (a) the ring model does not keep its clay. About half a percent goes wrong per pull and it adds up: +34% over the large vase, -27% over the small one; MuJoCo ends its throws with
  92-100%. Some walls end up with negative thickness. (b) Its data never went past three pulls, so it has not seen mid-throw walls. (c) The collapse rule weighs collapses and holds equally, so it flags 20% of the
  pulls in these throws. Holding the clay fixed after each pull does not repair it alone (the walls still degrade). Next: clay kept by construction, plus MuJoCo pulls from the middle of throws, up to 30 in a row, from fitting
  potters only (`scripts/06_ring_long.py`), and a check that chains pulls. New whole throws by the judging potters then decide.
- 2026-12-25, step 6: Shreya: nothing more is pushed until the fixed ring model passes.
- 2026-12-25, step 6, fixing the ring model: replaying MuJoCo's own pulls from the middle of throws (7 sequences, 63 pulls so far), the current model stays 0.04-0.06 cm from it after up to 27 pulls in a row. The big misses come
  from the start of throws: thick squat clay barely moves in MuJoCo and climbs in the ring model. 40-79% of a throw's pulls are in its first three moves, so jobs 40-79 of `scripts/06_ring_long.py` start there and run first.
- 2026-12-25, step 6: the machine restarted; saved pulls and throws were intact and both runs carry on. With 12 sequences (124 pulls, five of them from the start of throws) the replay stays at 0.05-0.06 cm over up to 30 pulls,
  early sequences included, so "the start of throws" above was too broad. Reading the six throws again with the collapse calls ignored: the four small ones end 0.12-0.20 cm from MuJoCo, the large vase 1.93 and the large
  sphere 0.69. So the faults to fix are the large pots and the collapse calls, with the clay drift in both. 25 of the 40 early-throw jobs are large pots.
- 2026-12-25, step 6, final test of the fixed ring model, fixed before the fixed model exists: new MuJoCo runs by the three judging potters (`scripts/06_ring_judge.py`, the step 3 script and settings). 40 random moves (seed 9, none of
  step 3's) and 8 throws, for each kind of pot the one with the median number of steps. Same four marks as before, on runs that hold in MuJoCo: at least 90% also hold in the ring model; moves at most 0.15 cm apart (median); throws at
  most 0.18 cm (median); on moves of 5 or more pulls and throws, closer to MuJoCo's end shape than the target is. MuJoCo's collapses are reported without a mark. Judged once, with the model and its settings frozen first.
- 2026-12-25, step 6, what was wrong with the ring model, found on step 3's runs (development data from here on). Large vase: MuJoCo's pot stalls at 6.5 cm in the first move, the ring model climbed to 9.9 and its wall thinned to nothing.
  Its rings also folded through each other just above the wheel, and its clay drifted. MuJoCo's walls never do that (1,068 pulls that held): every piece of wall climbs at least 27% of its length and the first level stays at the
  floor's height. Changes: clay kept exactly in every pull, no folds, the wall re-spaced into 12 mm pieces after a pull as MuJoCo does, a learned correction of wall thickness, and a collapse rule at the natural rate of collapses.
  On step 3's throws with collapse calls ignored: large vase 1.93 to 0.46 cm from MuJoCo, large sphere 0.69 to 0.27, large bowl 0.19 to 0.60 (worse), small ones 0.09-0.37. Better, not enough (0.18 needed).
- 2026-12-25, step 6: what is left comes from shapes MuJoCo never showed it. So the ring model throws 120 random throws of the fitting potters itself, and MuJoCo makes 360 of the pulls it met there (`scripts/06_ring_visit.py`), then
  it is refitted. This replaces the rest of the random early pulls (jobs 56-79 of `06_ring_long.py`), which teach less for the same time.
- 2026-12-25, step 3: the large bowl throw held all 8 moves, 0.232 cm off its target (14.6 of 16.5 cm tall). Only the large cylinder is left (5 of 8 moves); one of its moves can take over 2 hours, so it now saves every pull.
- 2026-12-25, step 6, first 21 MuJoCo pulls from shapes the ring model visits: a pull there moves the outline only 0.039 cm (median; 0.095 in the random pulls) and the ring model misses by 0.026, two thirds of the movement. Small each time,
  but it adds up over the 47-123 pulls of a throw. The random pulls were mostly bigger than what the script really asks for.
- 2026-12-25, step 6: the 360 visited-shape pulls are in (292 held, 68 collapsed). Before the refit the model missed them by 0.033 cm (a pull moves the outline 0.053) and called 10% of the collapses. Refitted with them, step 3's throws end
  0.26 cm from MuJoCo (median of the six that held; 0.32 before, 0.18 needed). The small pots are near the mark, the large ones are not.
- 2026-12-25, step 6, ways of fitting, compared on potters left out in three groups (step 3's throws driven by models that never saw a third of the potters): averaging several learners helps (0.24 to 0.17 cm), fitting the mean instead of
  the typical pull hurts (0.39-0.42). MuJoCo repeats a pull to 0.001 cm, so all of the miss is the ring model's.
- 2026-12-25, step 6, two faults found by comparing the ring model's shapes with MuJoCo's end states. (a) The foot crept: it is stuck to the wheel and never moves during a pull in MuJoCo, but the learned thickness correction moved it by up to
  0.6 mm a pull, until its inside reached the smallest radius allowed (16 mm). (b) The wall's slices were turned with the wall, which misses their angle by more (1.5-2.0 degrees) than assuming no turn (0.9-1.5). Now the foot stays put, and the turn is learned.
  Left-out potters: single pulls 0.035 to 0.033 cm, large vase 0.8 to 0.3, large sphere 0.19 to 0.07 cm; median over the throws about 0.19, so still not enough. Fitted on everything it was no better (0.24): the fits still differ a lot.
- 2026-12-25, step 6, why the large vase still drifts: MuJoCo repeated that step 3 throw with every pull written down (for looking, never fitted). The outlines agree except at the rim. In MuJoCo the inside of the rim climbs above the
  outside (a lip of about 1.5 cm), and the outside stops rising; the ring model was not told how the wall is tilted. It is now. Whole MuJoCo throws by the script (`scripts/06_ring_script.py`: fitting potters, three throws of each kind of pot,
  up to 60 pulls each, none of step 3's) come next, because neither the random pulls nor the ring model's own shapes show such rims. The second round of visited shapes was stopped after 129 of 600 pulls: they came from the faulty foot.
- 2026-12-25, step 6, with the rim inputs: left-out potters 0.19 cm from MuJoCo at the end of step 3's throws (large vase 0.18-0.27). Fitted on all fitting potters: median 0.11 cm over the six that held (large vase 0.52, large sphere 0.30,
  large bowl 0.12, small ones 0.05-0.10). Step 3's throws are what the model is being fixed on, so this is not a pass.
- 2026-12-25, step 6, that same model on 12 new whole MuJoCo throws it had never seen (up to 60 pulls, `06_ring_script.py`; four more collapsed): median 0.17 cm from MuJoCo, but three ended 1.3-1.9 cm off (a large vase, a large bowl, a small bowl).
  In both bowls it goes wrong once the pot is far narrower than the target (over 1 cm): MuJoCo hardly moves there (0.02-0.05 cm a pull) and the ring model misses by 0.1-1.4 cm. No earlier pulls had such shapes. These throws now go into the fit.
- 2026-12-25, step 6: all 24 whole MuJoCo throws are in (1,194 pulls; 5 collapsed). Fitted with the first 16 of them, the model got better on whole throws of left-out potters (median 0.16 cm, 12 throws) but worse on step 3's large bowl
  (0.8-1.2 cm, 0.1-0.5 before) and large sphere. Reason found in the physics, before any learned part: it treats a flared wall like an upright one. Where a wall leans out by more than 1.2 (radius per height), MuJoCo's hardly moves when
  pushed in (asked 5.6-6.8 mm, moved 0.2 mm the other way) and the ring model moved it 1.7-2.8 mm. So how far a wall gives now depends on its lean, with two new constants (against the lean, along it) fitted like the others. Physics alone,
  typical miss per pull: whole throws 0.031 to 0.026 cm, random pulls 0.053 to 0.052.
- 2026-12-25, step 6, correction: the comparison of whole scripted throws above (0.17 cm median, "three ended 1.3-1.9 cm off") stopped both models after 60 pulls, when they could be on different steps of the throw and so shaping different targets.
  Compared at the end of each step that MuJoCo finished, as step 3's throws and the final test are, the same model (rim inputs, never fitted on these throws) is a median 0.09 cm from MuJoCo at the last finished step of 22 throws, against 0.20 for
  the target itself. The two large pots said to be 1.5 and 1.3 cm off are 0.09 and 0.13. Four are far off: a small bowl 1.86, a large cylinder 0.94, a small cylinder 0.79, a large vase 0.49.
- 2026-12-25, step 6, where those four come from: given exactly MuJoCo's commands from the first pull to the last, the model stays 0.05 cm (median) from MuJoCo over 42 runs of up to 60 pulls, so the clay is modelled well. The script reacts to small
  differences: it ends a move after two pulls in a row that gain under 0.2 mm on the outline and under 0.5 mm in height, and the model misses a pull's climb by 0.35 mm (typical). In three of the four, MuJoCo gave up after 2-8 pulls, 1 cm or more short of the target,
  while the ring model climbed on. The small bowl is the flared wall. The rule is part of step 3's script and the final test, so it stays.
- 2026-12-25, step 6, lean physics with all 24 throws, left-out potters: 22 whole throws end a median 0.11 cm from MuJoCo (worst 0.67; the target itself 0.20), the flared small bowl 0.12 instead of 1.86. Step 3's throws, longer and also
  left out for a third of the potters: median 0.24, so not ready. Two causes. (a) Moves that end a few pulls apart, as above. (b) A small steady bias: on the large vase the model climbs 0.2-0.6 mm too much per pull once the pot is over 8 cm,
  which adds up over 47 pulls. The typical climb miss is 0.15 mm on pulls it was fitted on and 0.29 on left-out ones, so more throws help (24 more are running); the steady part is also there on fitted pulls, so script-like
  pulls get more weight than the big random ones (being tested).
- 2026-12-26, step 6: three times the weight on script-like pulls did not help left-out potters (step 3's throws 0.23 cm, the 22 others 0.12), dropped. Nothing MuJoCo has and the model lacks explains the climb misses (out-of-roundness a little,
  rank correlation 0.2; mesh rows, row length and finger force nothing). The misses of neighbouring pulls in a throw go together (0.65), so whole throws teach little per pull: the 24 extra whole throws are paused after two, and MuJoCo makes 1,008 single
  pulls from 336 throws by the ring model instead (rounds 3-5 of `06_ring_visit.py`, each round picked by a model that had not seen a third of the potters; no judging potters).
- 2026-12-26, step 6: a second learner that looks at the whole pull at once (a Gaussian process) fits in 2 seconds instead of 13 minutes and misses left-out climbs by 0.13-0.25 mm instead of 0.29. Averaged with the first: the 22 throws
  0.105 cm, step 3's throws 0.23 cm. What is left is mostly the script ending a move early or late, because the climb per pull sits near its 0.5 mm limit; once a large bowl fell far behind, it went where there are no pulls and blew up (3 cm).
  From a quarter of the pulls to all of them the left-out miss falls by about 30%, so the 1,008 new pulls should still help.
- 2026-12-26, step 6: a third learner for one number, how much a pull raises the pot, cuts the typical left-out climb miss on script throws from 0.20 to 0.17 mm, but whole throws did not get better with it (22 throws 0.14 cm, step 3's 0.37), so it is
  not in yet. Is the script itself too touchy for any model to pass? No: with a start radius 0.1% larger or smaller, 13 of 14 throws in the ring model end within 0.05 cm of each other (median 0.02); only step 3's large bowl does not (0.69). So the misses are the
  model's steady error, not chance. This was measured in the ring model, not in MuJoCo.
- 2026-12-26, step 6, with the first 658 of the 1,008 new pulls (left-out potters, step 3's runs and scripts are development data): the average of the two learners ends step 3's full throws 0.16 cm from MuJoCo (0.23 before) and the 22 other throws 0.07 cm
  (0.105). All four marks, rehearsed with collapse calls on: it holds in 42 of 43 runs that hold in MuJoCo, moves 0.039 cm, throws 0.10 cm, long runs 0.064 against 0.167 for the target; but it falsely calls 3 of the 22 other throws collapsed after drifting off (a large bowl by 3 cm).
  The whole-pull learner alone also clears all four (43 of 43; 0.039; 0.116; 0.057 against 0.177) and calls none of the 22 collapsed (0.096 cm). It is simpler, so it replaces the other one if that stays so with all the pulls.
- 2026-12-26, step 6: is the average wall section enough to predict a pull? Yes. Recorded pulls from the middle of whole throws, made again in MuJoCo from a clean round pot with the same section, end a median 0.004 cm from the original (16 pulls, climb 0.04 mm apart); the model
  misses by 0.018. So the rest can be learned from more pulls. Also tried: MuJoCo's section changes volume by up to 0.3% per pull while the model keeps it fixed; learning that change made no difference, dropped.
- 2026-12-26, step 6, one learner from here on: the ring model now is the physics plus the whole-pull learner (settings tuned on left-out fitting potters, `TUNED` in `06_ring_fit.py`); the ridges and nets go. Rehearsal with everything fitted without the left-out potters, 705 of the
  1,008 new pulls in: holds in 43 of 43 runs that hold in MuJoCo, moves 0.043 cm, throws 0.099 cm (6), long runs 0.058 against 0.177 for the target, 2 of 4 collapses caught; the 24 other scripted throws 0.076 cm, none falsely called collapsed. 7 of those 30 throws are
  over 0.18 cm (worst: large cylinder 0.88, large vase 0.42, large bowl 0.34), so with about 8 judged throws the median can still land over the mark by chance, but probably not. Next: when all the pulls are in, fit once more, repeat this rehearsal, freeze, then make the judging runs.
- 2026-12-26, step 6, all 1,008 pulls are in (21 were made twice by mistake and came out identical; copies dropped). Rehearsal again: 43 of 43, moves 0.040 cm, throws 0.088, long runs 0.055 against 0.177, 6 of 30 throws over 0.18.
- 2026-12-26, step 6, a problem found before freezing: the rule from 25 Dec that calls a collapse only when it is more likely than not stops whole throws from being called collapsed by mistake, but it fails the older mark for single pulls (balanced accuracy at least 0.75):
  it caught 27% of the collapses of left-out fitting potters, 25% on the 71 judging pulls of 25 Dec (balanced 0.625). That side effect was not written down when the rule was changed. A model that misses most collapses would also teach a robot to be reckless.
  New rule, same data: a kernel logistic rule that sees the whole pull (`fit_fall`), with the call at log odds -0.5 instead of 0. Left-out fitting potters: ranks a collapse above a held pull 94.7% of the time (84.0 before), catches 58%, wrongly stops 2.1% of held pulls, balanced 0.78.
  Rehearsal of the four marks with it: 41 of 43 hold (22 of 24 for the other throws), moves 0.041 cm, throws 0.096 (5), long runs 0.052 against 0.182; 1 of 4 of step 3's collapses caught. The two marks pull against each other, so there is little room on either: a lower cut fails
  the throws, a higher one the pulls. More pulls do not help (same result from half of them). So the ring model stays a poor judge of collapses near the edge; what it learned near there must be checked in MuJoCo.
- 2026-12-26, step 6, FROZEN before any judging run was started: `src/wheel/ring.py`, `ring_pot.py`, `ring_params.npz`, the settings in `06_ring_fit.py`, and the script and settings of step 3. Two tests, each once, both must pass before the ring model is used or pushed. (a) The whole-throw test
  as fixed on 25 Dec (40 moves, 8 throws, `06_ring_judge.py`, then `06_ring_throws.py judge`). (b) The single-pull test of 24 Dec with the same marks, on fresh pulls, because the old 71 have now been looked at three times: 80 random jobs by the three judging potters
  (`06_ring_judge.py pulls`, then `06_ring_fit.py judge`). If either fails, the numbers are reported as they are.
  Fingerprints (first 12 of sha256): src/wheel/ring.py 9780df85971b, src/wheel/ring_pot.py a512c4892772, src/wheel/ring_params.npz fdbfa61fcddf, scripts/06_ring_throws.py cf2017b308c7, scripts/06_ring_fit.py fa9bab8c9945, scripts/06_ring_judge.py 964903f5a230, scripts/03b_real_clay.py 4a12f2ddc4dd, src/wheel/pot.py 2a666fabc5be.
  The frozen model, fitted on all nine fitting potters, passes on step 3's development runs (95% hold, moves 0.038 cm, throws 0.117, long runs 0.053 against 0.167), but the large bowl still drifts 2 cm off and is called collapsed.
- 2026-12-26, step 6, single-pull test (b) of the frozen model, run once on 80 fresh jobs by French4, Multani5 and Prajapati2 (195 pulls, 34 collapses): PASS (`data/outputs/06_ring_fit.json`). Outline 0.0328 cm (0.05 allowed, and 0.0333, a third of the 0.100 cm a pull moves there),
  height 0.045 cm (0.1 allowed), collapse accuracy 0.91 (0.75 needed; 29 of 34 caught, 4 of 161 held pulls wrongly stopped), far more than 100 times faster. The "a third" half is only just met: drawing the 80 pots again at random, the ratio runs from 0.28 to 0.39 and is under
  a third 63% of the time. By potter the ratio is 0.32 (French4), 0.32 (Multani5), 0.42 (Prajapati2, whose pulls move the clay least). The whole-throw test (a) is still being made; nothing is used or pushed before it.
- 2026-12-26, step 6, whole-throw test (a) of the frozen model, run once on 40 moves and 8 throws by French4, Multani5 and Prajapati2: PASS (`data/outputs/06_ring_judge.json`). With test (b) passed as well, the ring model may be used for training. The four marks, on the 39 runs that hold in MuJoCo:
  38 also hold in the ring model (97%, 90% needed); moves 0.039 cm apart (36 moves, 0.15 allowed); throws 0.115 cm (0.18 allowed); long runs 0.066 cm against 0.154 cm for the target.
  How far to trust it: the throw mark rests on very little. 5 of the 8 throws collapsed in MuJoCo, so only 3 could count, and the ring model wrongly called one of them collapsed (large bowl 326, 0.59 cm off by then); the 0.115 is the median of the other two. With all three it is 0.127, still under the mark.
  Of the 9 runs that collapse in MuJoCo it calls 4 (4 of 5 throws, 0 of 4 single moves). It carried one tall cylinder (120) through all ten moves that falls after two in MuJoCo. So a robot trained in it can learn moves that real MuJoCo clay does not survive: anything learned in it is checked in MuJoCo before it counts.
- 2026-12-26, step 3, seen in the same runs: step 3's scripted robot does much worse on throws it was not tuned on. In MuJoCo it finished 3 of these 8 whole throws (0.15, 0.22 and 0.29 cm from the target, inside the 0.36 cm tolerance); the other 5 collapsed, four of them in the first three moves. On step 3's own
  eight throws, 6 of the 7 done so far held. Single moves are fine: 36 of 40 held. The settings stay as they are for now; step 5, which runs the script on all four routes, has to report collapses next to accuracy, and a better script or a smaller set of targets is a decision to make there, before its runs.
- 2026-12-26, step 6, pushed (`e42c11a`). Then, before step 5, a first look at why the script loses throws (89 moves inside 15 whole throws, step 3's and the judging ones): the pots do not climb. Moves that ask for 20-50% more height typically get none (40 moves), and over whole throws a pot stands at 84% of the
  asked height (median), against 99% for single moves. The outline error hides much of it. Moves asking for 50% more height or above collapse more often (3 of 18 against 3 of 71), but that is too few to call it the cause. 68% of the real training throws have such a step, so step 5 would meet it all the time.
- 2026-12-26, step 3 is complete: the large cylinder held all 8 moves, 0.212 cm off its target and 29.6 of 33.0 cm tall. All eight throws: 7 held, 1 collapsed (small sphere), 5 ended inside the 0.36 cm tolerance (large vase 0.97 and large sphere 0.45 did not). With the 8 judging throws that is 10 of 16 held, 8 of 16 inside
  the tolerance. MuJoCo again warned about an ill-conditioned solve; it has done so since 24 Dec, so it is not new to this run.
- 2026-12-26, correction to the climb note above: "the pots do not climb" is too broad. In the 61 moves that ask for at least 20% more height, cylinders gain 63% of it (median), spheres 40%, bowls 32%, vases none. In 15 of the 37 that gain less than half, the outline already counts as a success, so part of
  this is the score not seeing the missing height and part is real stalling. 4 of the 61 collapsed.
- 2026-12-26: Shreya: fix the climb first, then go on with step 5.
- 2026-12-26, step 3 again, why pots end short: in 96 MuJoCo pots at the end of a scripted move the ones that end short have a wall about 1.3 times the target all the way up. The clay pushes the fingers apart, so a pinch at 0.9 of the target wall stops biting before the wall is thin enough, and the stop rule then ends the move.
  In the ring model (fitting potters only) today's script does as badly as in MuJoCo: 48 throws, 69% hold, 50% end inside 0.36 cm, 0.89 of the asked height; 48 others 60%, 42%, 0.87.
  Tried there: a tighter pinch alone (more height, more collapses), bigger pulls (more collapses), smaller pulls (fewer collapses, no height), more patience (helps both a little), height before width (no help), picking the best safe pull greedily (gets stuck).
  What works: pinch at 0.80-0.85, ask for 25-50% more height than is missing, never ask a pull to thin the wall by more than 20% anywhere, let steps double once instead of twice, stop only when outline and height are both close or nothing moves any more. On 48 throws the search never saw: height 0.96
  (was 0.87), inside 0.36 cm 54-56% (was 42%), and with height within 10% as well 42-48% (was 19%). Collapses did not improve (58-62% hold, was 60%), nearly all of them 2.25 kg pots, often after some 30 pulls close to the target. Whether MuJoCo agrees about those is being checked now on 144 such pulls (`06_ring_visit.py`, round 6).
  For this the pinch may differ by height: `Pot.trace` now also takes `gap` as a list (one number works exactly as before).
- 2026-12-26, step 3 again, MuJoCo on 144 of the new script's pulls, started from ring-model shapes: of 47 the ring model calls collapses 20 are, of 33 near misses 3 are, of 64 calm ones none. So near the edge its calls on this script are no better than a coin.
  A fault found in my own data: 79 of the collapses in `06_ring_visit.jsonl` (71 in rounds 1-5, 8 in round 6) happen before the fingers touch the pot. They come from pasting a ring-model shape into MuJoCo's mesh, not from a pull; none of the 187 collapses of pots MuJoCo shaped itself is like that. The frozen collapse rule learned from 71 of them.
  Leaving them out changes little (left-out potters: ranks a collapse above a held pull 93.6% of the time, 94.5 with them). They will be left out of the next fit. Pasted pots also break about 25 times as often per pull with the same script (10% against 0.4%), so how often the new script really collapses is only read from whole MuJoCo throws.
- 2026-12-26: are MuJoCo's collapses the clay or the solver? Ten collapsed first pulls (0.75 kg, real outlines) again with half the time step: 8 still collapse, 7 of them within 0.5 s of the same moment, 2 borderline ones hold. Four times the solver iterations changed nothing in the two tried. So they are mostly not solver errors. The mesh size was not varied.
- 2026-12-26, the script that climbs, settings in `scripts/03h_climb_check.py` (`CLIMB`). First step 3's eight throws in MuJoCo (`dev`, to find faults). Then, frozen, once, the 48 runs by the three judging potters that the old script has already made (`test`). Pass mark, written before any whole MuJoCo throw with it was finished:
  (1) it climbs: at least 4 of the 8 throws end inside 0.36 cm with the height within 10% (old script: 1), and the median height of the throws that hold is at least 0.93 of the asked one (old: 0.89); (2) it does not break more pots: at least 3 of the 8 throws hold (old: 3) and at most 4 of the 40 single moves collapse (old: 4);
  (3) single moves stay accurate: median error at most 0.2 cm. If it fails, the old script stays and the numbers are reported.
- 2026-12-26, the script that climbs, first whole MuJoCo throws (`dev`, 3 of 8 finished; the run hit the two-hour limit and was started again from its saved pulls). Small cylinder: held, 0.10 cm off and 17.7 of 18.5 cm tall (old 0.16 cm, 16.1). Small sphere: fell in move 6 of 8 (old: in move 5). Small bowl: fell in its last move (the old script held it).
  Why, from every pull MuJoCo made of its own pots (2,061 pulls, 7 falls, both scripts): a pull is about as risky with either script (5 of 1,314 old, 2 of 747 new), but the new one makes more pulls (65-160 a throw, not finished; old at most 60 in this data).
  6 of the 7 falls came after the wobble had grown by more than 0.5 mm over five pulls, which is so before 387 of the 2,061 pulls; 1 fall in the other 1,600 or so. Seven falls are few, so this is a lead and not a finding.
  A flaw in the script: a pull that gets under 30% of what it asked doubles the next step, also when the pot is sinking. The small sphere sank 0.5 cm, then 0.9 cm, was then asked for a bigger step and fell. Tried now, from the saved pots at the start of those two moves: halve the step when a pull sinks the pot by more than 1% of its height or the
  wobble has grown by 0.5 mm. In the ring model this rule changes little (96 fitting throws: 67% to 71% held, height 0.95 both), and it cannot see wobble, so MuJoCo decides.
- 2026-12-26, easing off, from the saved MuJoCo pots at the start of the two moves that fell. Unchanged script: both fall again at the same pull. Easing off (halve the step after a pull that sinks the pot by over 1% of its height or leaves the wobble over 0.5 mm above its lowest of the last five; then no low start and no extra height for a pull):
  both finish the throw, small sphere 0.225 cm off and 11.7 of 12.8 cm tall, small bowl 0.148 cm and 7.5 of 8.0. The rule was made from these two falls and any small change might have saved them, so the same two are being repeated with the pinch at 0.84, 0.86 and 0.87 (0.85 is the setting), with and without the rule.
  Version 1 (no easing off) ended with 4 of the 8 `dev` throws finished: small vase held (0.11 cm, 11.5 of 11.9 cm; old 0.36 cm, 9.4), small cylinder held, small sphere and bowl fell. Its large pots were stopped part-way, with none fallen at that point, and are not counted. Version 2 = version 1 + easing off, the same eight throws from the start.
- 2026-12-26, was the easing off luck? The same two moves with the pinch at 0.84, 0.85, 0.86 and 0.87. Without the rule the small sphere falls 4 of 4 times (always at the third pull) and the small bowl 2 of 4; with it neither falls (0 of 8), and all eight end inside 0.36 cm with the height within 10%. So for the sphere it is the rule; the bowl sat on the edge and small changes also decide it.
  First whole throw of version 2: small bowl held, 0.164 cm off, 8.0 of 8.0 cm tall (old 0.147 cm, 7.1; version 1 fell).
- 2026-12-26, version 2, whole MuJoCo throws (`dev`), 3 of 8 finished, all 3 held, inside 0.36 cm and within 10% of the height: small bowl 0.164 cm, 8.0 of 8.0 cm; small sphere 0.109 cm, 12.2 of 12.8 cm (it fell under the old script and under version 1); small cylinder 0.100 cm, 17.7 of 18.5 cm. The old script on the same three: 2 held, height 0.88 of the asked one, none within 10%.
  The small vase and the four large pots are still being made (two-hour limit reached, started again from the saved pulls). They are the harder half: most collapses of this script in the ring model were large pots. It is also slower: 77-143 pulls for a finished throw, over 160 for the vase so far.
- 2026-12-26, version 2, two more whole MuJoCo throws (`dev`, 5 of 8 finished, all 5 held and inside 0.36 cm, 4 of them within 10% of the height): small vase 0.117 cm, 11.5 of 11.9 cm (old 0.355 cm, 9.4); large sphere 0.223 cm, 15.1 of 16.9 cm (old 0.450 cm, 13.4), just outside the 10%. Large bowl, cylinder and vase are still being made, none fallen so far.
- 2026-12-27, version 2, large vase (`dev`, 6 of 8 finished, all 6 held and inside 0.36 cm, 5 within 10% of the height): 0.147 cm, 15.4 of 15.7 cm (old 0.966 cm, 10.5). Large bowl on its last move; large cylinder in move 6 of 8 at 30.0 of 33.0 cm, wobble up to 7 mm.
  Seen in the large cylinder's pulls: the eased pulls (no low start) stop the sinking but do not take the wobble out. It crept from 1.4 to 7.1 mm (2.4% of the height) over 17 eased pulls that gained 0.9 cm together, then levelled off; earlier in the same throw it fell back to about 1 mm once the pulls started low again. Nothing is changed for this unless the pot falls.
- 2026-12-27, version 2, all eight whole MuJoCo throws (`dev`) are finished. Large bowl: held, 0.329 cm, 15.5 of 16.5 cm (old 0.232 cm, 14.6). Large cylinder: FELL in move 6 of 8 at about 30 cm (the old script held it: 0.212 cm, 29.6 of 33.0). New script: 7 of 8 held, 7 inside 0.36 cm, 6 of those within 10% of the height, held throws at 0.96 of the asked height (median).
  Old script on the same eight: 7 held, 5, 0, 0.87. So it climbs, but it is not finished: both scripts lose one pot, a different one.
  Why it fell: the easing off compares the wobble with the last five pulls only. The wobble crept to 7 mm, stayed there, and so counted as steady; the script went back to normal pulls and doubled its step twice with the wobble still at 4-5 mm. It fell on a pull that asked for 54 mm more height.
  Over all practice pulls of versions 1 and 2: no fall in some 1,090 pulls with the wobble under 2 mm, about 180 of them asking for 30 mm or more; all 3 falls came at 2.6-4.4 mm.
  Also, one pull each from the saved pot (wobble 7.1 mm): a gentle pull that keeps the low start takes it to 6.0 mm, and from 3.5 to 1.8 mm at four fifths of the height; three kinds of smoothing pull that hardly thin the wall leave it at 6.8-7.1. Version 2 skips the low start when a pot wobbles, which looks like the wrong way round.
  Being tried from the saved pot at the start of move 6: remember the wobble until it is gone; keep the low start; both; and a plain 2 mm limit. The test on the judging potters has not been run and waits for this.
- 2026-12-27, large cylinder, finishing the throw from the saved pot at the start of move 6 (first two hours). Keeping the low start alone: fell again, 38 pulls into the move at 31.7 cm, on a pull asking 34 mm more just after a wobbly stretch. The three that remember the wobble are standing: remembering alone finished moves 6 and 7 and is in the last one (30.9 cm);
  with the low start as well, and with the 2 mm limit, both still in move 6 at 30.7 cm (identical so far). So remembering is what counts. The low start looked better in the one-pull trial but not over a run: the wobble still grew to 6.6 mm with it.
  A second gap: the memory is lost when a new move begins. The one that finished move 7 began it with a wobble of about 6.5 mm and a normal pull, and the wobble jumped to 37 mm; it recovered, but that was luck. The 2 mm limit covers this, so a fourth run now has the memory and the limit without the low start.
  Note on the restarts of 26 Dec (easing off, luck check): pots are saved just before the base-narrowing step, and those restarts left that one step out. They still fell at the same pulls as the full throws. From now on the step is done, and unchanged rules give exactly the saved pulls again.
- 2026-12-27, large cylinder, the four versions from the start of move 6, finished. Remembering the wobble within a move: all 8 moves held, 0.168 cm off, 31.4 of 33.0 cm tall. The same plus the 2 mm limit: held, 0.315 cm, 30.2 cm. Low start plus memory, and low start plus the 2 mm limit: both FELL at the second pull of move 7.
  Correction: the note above says the 2 mm limit covers the start of a move. It does not. In all four runs the first pull of move 7 was a normal one on a pot wobbling by 6 mm or more; the wobble jumped to 37 mm (without the low start before it) or 136 mm (with it). The two that held were lucky there. So the low start is dropped, and the gap at the start of a move is real.
  A fixed limit is also the wrong tool: on the practice throws wide pots (bowls, spheres, vases) run at 2-5 mm all the time and hold. On the recorded wobbles a 2 mm limit would slow 61% of the large sphere's pulls and 28% of the large vase's; a memory kept from one move to the next slows 42% and 6%.
  Being tried now (version 3 candidate): the memory, and the small step, are kept when a new move begins. Large cylinder from the start of move 6 with the pinch at 0.84, 0.85, 0.86 and 0.87, and version 2 at 0.84, 0.86 and 0.87, to see whether it is the rule or luck. If the rule does not lose fewer pots than version 2 here, it is not adopted.
- 2026-12-27, large cylinder from the start of move 6, keeping the wobble memory into the next move (version 3) against version 2, by pinch: version 3 held at 0.84, 0.85 and 0.86 (0.306, 0.340, 0.350 cm off; 31.4, 31.2, 29.8 of 33.0 cm); version 2 held at 0.84 and 0.86 (0.147, 0.141 cm; 31.3, 31.5 cm) and fell at 0.85. 0.87 is still running for both.
  Read plainly: version 3 has not fallen, but the only fall of version 2 is the one the new rule was made from, and where version 2 holds it ends closer to the target. The new rule keeps a wobbling pot on small steps, so it stays short of the last bit of shape. So this check alone does not show that version 3 is better.
  `Pot.pull` has the rule as `mem` (off by default). Checked without simulating: with it off, all 1,150 saved pulls of version 2's eight practice throws are asked for again exactly; with it on, all 181 pulls of the three finished version 3 cylinder runs.
  Decision rule, written before any whole version 3 throw is made: the same eight practice throws with version 3. It replaces version 2 only if all 8 hold (version 2: 7) and at least 6 end inside 0.36 cm and within 10% of the height (version 2: 6). Otherwise version 2, the simpler one, is frozen. The frozen one then takes the test on the judging potters, once.
- 2026-12-27, version 3 (remember the wobble, also into the next move) is dropped by the rule written before its throws. The four small practice pots stood but were never built up: 5.5 of 8.0, 5.4 of 12.8, 5.1 of 18.5 and 4.8 of 11.9 cm tall, 0.9 to 4.1 cm off (version 2: 0.10-0.16 cm, all within 10% of the height). None of the four counts, so 6 of 8 can no longer be reached.
  Why: every pot picks up about half a millimetre of wobble in its first pulls. The rule remembers the level before that, waits for a return that never comes, and keeps the steps so small that each move is given up. The estimate made on recorded wobbles missed this, because small steps also change what happens next.
  The four large pots were not run with it, and the two cylinder runs at pinch 0.87 were stopped unfinished (both standing in move 6), since neither could change the decision. The rule is taken out of `Pot.pull` again; version 2 replays all its 1,150 saved pulls exactly.
- 2026-12-27, step 3 again, FROZEN before any judging run with it was started: version 2 (`CLIMB` + `EASE` in `scripts/03h_climb_check.py`) and `Pot.pull`. Test: once, the 8 throws and 40 single moves by French4, Multani5 and Prajapati2, paired with the old script, with the pass mark of 26 Dec unchanged. If it fails, the old script stays and the numbers are reported.
  Known weakness going in: it lost one of eight practice throws, the tallest pot, when a wobble that had levelled off was taken for steady. Fingerprints (first 12 of sha256): src/wheel/pot.py 538a643200d5, scripts/03h_climb_check.py 99c164f07889, scripts/06_ring_script.py 7e5945ec082c, scripts/03b_real_clay.py 4a12f2ddc4dd, data/outputs/06_ring_judge.jsonl e1236ca735f4.
- 2026-12-27, step 3 again, the one test of version 2 on the judging potters is complete (8 throws, 40 single moves, same ones as the old script; `data/outputs/03h_climb.jsonl`): it FAILS. The old script stays.
  Mark 1, climbs: 1 of 8 throws ends inside 0.36 cm and within 10% of the height (4 needed; old 1), held throws stand at 0.85 of the asked height (0.93 needed; old 0.89). Failed.
  Mark 2, does not break more: 2 of 8 throws hold (3 needed; old 3). Failed. 3 of 40 single moves collapse (4 allowed; old 4), so that half is met.
  Mark 3, single moves: median error 0.131 cm (0.2 allowed; old 0.128). Met. But 29 of 40 count as inside 0.36 cm and within 10% of the height (old 32), and three pots are left 0.8-1.4 cm off, which the old script never did there.
  By throw: 742, 433, 120, 54 and 536 fell under both scripts, two of them one move later with the new one; 675 held under the old one and fell in move 6 of 9; 224 held under both but worse (0.788 against 0.286 cm); 326 held under both, taller (13.1 against 11.9 of 12.8 cm) but less close (0.327 against 0.223 cm).
  So what looked like a clear gain on the eight practice throws (7 held, 6 good, against 7 and 0) was mostly fitted to those pots. The practice throws were used to find the faults, so they could not show this; the test did.
  These eight throws have now been looked at. Any later script would need throws nobody has looked at to be judged on.
- 2026-12-27, step 5, fixed before any run (`scripts/05_routes.py`). Decision on the script: the old one, as pushed, with nothing changed. `src/wheel/pot.py` is back to the pushed version; version 2's changes are kept as `data/outputs/superseded/03h_version2_pot.patch`.
  Decision on the targets: all of them, not only the ones the script can hold. Choosing throws by what the script does with the potter's steps would favour one route.
  Throws: 48 training throws the script has never been run on, drawn at random with a fixed seed: four from each of the 12 training potters, one of each form, two small and two large; each of the 8 kinds of pot comes six times. Test potters stay closed. 48 x 4 routes = 192 MuJoCo throws.
  The four routes get the same start, the same number of moves as the potter made and at most 60 pulls a move, so only the in-between targets differ. Route a aims every move at the final shape and stops once within 0.15 cm of it (the script's own "there"). Without this it would get one move, and one stall would end it.
  Scores, per the rules at the top: collapse rate and outline error on held pots, always together; success = held and inside that potter's own tolerance for that form and mass (`04_tolerance.csv`), not the 0.36 cm median. Also reported: height, success with height within 10%, wobble, finger force, pulls.
  Headline comparisons: potter's steps minus evenly spaced, and minus lowest stress, in success rate and in collapse rate, on the same throws. Minus straight is reported too. A difference counts only if its 95% interval (bootstrap over the 12 potters) leaves out zero; otherwise the write-up says no difference was shown, with the interval.
  All 48 are run whatever the first ones show. With 12 potters and four throws each only large differences can be seen, very roughly 15-20 points; a smaller one would be missed.
  Preview: the same on all 475 training throws in the ring model, to find faults in the runner and to see how long MuJoCo will need. It does not count as a result, because that model caught only 4 of 9 real collapses.
- 2026-12-27, step 5, check of the runner: on throw 54 with the potter's steps it repeats the judging run exactly (fell at the third pull, 1.684 cm, 8.5 cm). Preview of the 48 throws in the ring model (`05_ring_preview.jsonl`), not a result:
  potter's steps 65% success, 25% collapse, 0.196 cm on held pots, 0.90 of the height; evenly spaced 31%, 15%, 0.523, 0.77; lowest stress 35%, 15%, 0.450, 0.75; straight 29%, 25%, 0.567, 0.75. So the potter's steps reach the shape far more often there and also collapse more often.
  Two reasons not to believe the size of it: the ring model learned from shapes along potters' own routes and from this script, and the script's settings were chosen on potters' steps.
  Controls in the ring model (`scripts/05_ring_controls.py`): straight-line shapes paced like the potter's reach 38%, so pacing alone does not explain it. With a script that gives up later, even steps go from 31 to 50%, straight from 29 to 48% and lowest stress from 35 to 44%, while the potter's steps stay at 65%: a third to a bit over half of the lead comes from the script quitting early on the other routes.
  Added now, before any MuJoCo result: whatever the 192 runs show, the later-quitting stop rule (stall 0.1 mm, climb 0.2 mm instead of 0.2 and 0.5) is also run in MuJoCo on the first 24 throws, all four routes, as a control. A lead of the potter's steps is only called the steps' own if it is still there. The main 192 runs are unchanged.
- 2026-12-27, step 5, the control is ready (`scripts/05_patient.py`), not started; it waits for the 192 runs. It takes over the old script's saved pulls until that script first gives up, because both do the same until then. Checked without simulating on the 16 finished runs: with the old stop rule all 16 come back exactly.
  How "still there" is read, written before any control run and with 16 of the 192 main runs seen: the same rule as for the main runs. The potter's steps' lead in success on the 24 control throws counts if its 95% interval over the 12 potters leaves out zero. If not, the write-up says the lead could not be told apart from the script quitting early.
- 2026-12-27, pushed at Shreya's word: this log and the result files of the failed test only. Not in the repo, because only what is tested to work is pushed: `scripts/03h_climb_check.py` and `03h_version2_pot.patch`. The step 5 scripts and results named above (`05_*`) follow when that step is done.
  For anyone refitting: the pushed ring model was fitted before round 6, on the first 1,497 lines of `06_ring_visit.jsonl`. The last 144 lines are round 6 and were never used for it.
- 2026-12-28, step 5, a second machine: Shreya's Mac can make the last 24 of the 48 throws (`scripts/05_share.py`) while the cloud works from the front. A throw counts only if one machine made all four of its routes, so the comparison between routes never mixes machines.
  A rule of mine is relaxed after seeing its result. The Mac had to give exactly the cloud's numbers on one small bowl (throw 252, four routes) or stop. Held, height and pulls are the same on all four; two errors differ by 0.001 cm (0.324 for 0.325, 0.252 for 0.251). The check now allows 0.005 cm, because MuJoCo repeats a pull only to about 0.001 cm and the routes are compared within a machine. No route result from the Mac had been seen apart from this bowl.
  Fixed now, before any other Mac run: the Mac first repeats two hard throws the cloud has finished (511 and 213: 4 falls, 4 held), and the report says on how many of the 8 the machines disagree about held or fell. That is reported as how much luck there is in a single pot on the edge; it does not decide whether the Mac's throws are used. If both machines made a throw, the cloud's runs count. The headline is all 48 throws; the cloud's own throws are also given alone.
- 2026-12-28, step 5, who runs what: the Mac is running since about 08:08 UTC (bowl check passed, then 511 and 213, then the last 24 throws). The cloud makes only what is left of the first 24 and then goes straight on to the control on them. So the control no longer waits for all 192 runs, only for the four main runs of the same throw, which is all it reads. Its reading rule was written on 27 Dec and does not change.
- 2026-12-28, step 5, how much the two machines disagree (511 and 213, all four routes, Mac numbers as reported by the Mac chat): held or fell is the same on 8 of 8, and the four falls are in the same move. Pulls are the same on 6 of 8. On the four that held, the error differs by 0.001, 0.001, 0.001 and 0.020 cm. So rounding moves a hard pot a little, and changed no outcome here. Eight runs cannot show that it never does.
- 2026-12-29, step 5, result. All 192 main runs (`data/outputs/05_routes.jsonl`; the Mac's 96 carry `"machine": "mac"`) and the 96 control runs (`05_patient.jsonl`) are finished. The Mac's own file (`05_routes_share.jsonl`, sha256 `bca03911...c15b7`) arrived whole; it also holds its 12 repeats of throws 252, 511 and 213, which do not count. Two separate calculations agree.
  48 throws, 12 potters. Potter's steps: 60% success, 27% collapse, 0.182 cm on held pots, 0.89 of the height. Evenly spaced: 35%, 17%, 0.462, 0.77. Lowest stress: 35%, 12%, 0.404, 0.78. Straight: 31%, 25%, 0.463, 0.78.
  Success, potter's steps minus evenly spaced +25 points (+2 to +48), minus lowest stress +25 (+10 to +40), minus straight +29 (+17 to +42): all three count by the rule. The one over evenly spaced is the weakest: without French1 its interval takes in zero.
  Collapse, minus evenly spaced +10 (-8 to +27), minus lowest stress +15 (+0 to +29, touches zero), minus straight +2 (-12 to +17): no difference shown, and what there is points to more collapses with the potter's steps, not fewer.
  Cloud's own 24 throws alone, success: +25 (+8 to +46), +21 (+4 to +38), +33 (+8 to +50). Mac's 24 alone: +25 (-8 to +58), +29 (+4 to +54), +25 (+4 to +46).
  Control, the script that quits later, first 24 throws. Successes out of 24, old then later script: potter's 13, 15; evenly spaced 7, 12; lowest stress 8, 10; straight 5, 7. Lead in success over evenly spaced +12 (-8 to +33), over lowest stress +21 (+0 to +42, touches zero), over straight +33 (+12 to +54).
  Read by the rule of 27 Dec: over evenly spaced and lowest stress, the lead could not be told apart from the script quitting early. Over straight it is still there. 24 throws are few, so this does not show that the lead is only the script's.
  Side scores that still favour the potter's steps with the later script: success with height within 10% (+29, +33 and +25 points, all leave out zero) and error where both held (-0.09, -0.18, -0.27 cm, all leave out zero). They were listed beforehand but are not the headline.
  On held pots, median of each pot's largest value: wobble 5.0 mm with the potter's steps, 3.6 evenly spaced, 3.6 lowest stress, 4.1 straight; finger force (model units) 159, 110, 117, 140. So the potter's steps also work the clay harder. Pulls a throw: 69, 61, 54, 48.
  Seen afterwards, not tested: the potter's steps fall early (11 of 13 falls in the first half of the moves); evenly spaced and lowest stress fall late (13 of 14 in the second half).
  Step 5's gate is met: without learning the routes differ in how close the pot gets, and no difference in safety was shown.
  Check on the second machine: planned again here, the Mac's 24 throws give the same asked heights on all 794 moves it made (to 0.1 cm), so both machines were given the same steps.
- 2026-12-29, step 7, the planner is built and waits for its cost (`src/wheel/cost.py`, blank, Shreya's). No result yet. Local only, no GPU used.
  What it does (`src/wheel/plan.py`): before every pull, 144 plans of three pulls in three rounds, tried in the ring model; the first pull of the best plan is made, then it plans again. A pull is how far the radius may move, how much height, upper or lower half, how tight the pinch, low start or not. It always heads for the route's current in-between shape, so routes still differ only in their shapes.
  Pulls stay inside what the ring model was fitted on (pinch .75-1.05, radius to 1.6 cm, height to +50%). "No more pulls in this step" is one of the plans, so there is no stall rule any more: in step 5 the stall rule could not be told apart from the potter's steps' lead. Limits as before: 60 pulls a step, a step is done within .15 cm.
  Checked (`scripts/07_plan.py check`): the batched ring robot (`src/wheel/many.py`) repeats the single-pot one exactly on 8 whole scripted throws. The first version did not: its walls were up to 3 mm off, from averaging a ratio. It came from a scratch script used on 26 Dec to try out script ideas in the ring model, so ring-model numbers logged that day (such as easing off, 67% to 71% held) may come from it. Run again on 48 throws with three scripts, the fault moves held and success by at most 2 points and changes no ordering. MuJoCo results and all of step 5 never used it. With made-up costs the planner beats the script's own pulls and as many random plans, makes no pulls when pulls only cost, and repeats itself. Three planned pulls ran in MuJoCo.
  Fixed now, before any cost exists: costs are tried out only on 16 practice throws (two of each kind, by the nine potters the ring model was fitted on, none of step 5's 48 or the ones used to tune the script), first in the ring model, then a few in MuJoCo. Then the cost is frozen and the same 48 throws of step 5 are made in MuJoCo, scored and compared exactly as there. Test potters stay closed.
  Known weakness: the planner looks for whatever the ring model scores well, including its mistakes, and that model is a poor judge of collapses. So numbers from the ring model never count, and the cost can see how unlike its fitted pulls a plan is (`strange`).
  Trying out one cost on the practice throws takes about 10 minutes here. Timed with the made-up cost of only closeness, which is not a candidate: in the ring model the pots that held were close on every route (0.14 to 0.17 cm), but 75% fell with the potter's steps, 56% straight, 19% evenly spaced and 19% lowest stress. Not a result, but it shows that the cost can tilt the comparison between routes.
  So, fixed now: a cost is chosen by its success and collapse over all four routes together, never by how far one route is ahead. Every cost tried is saved with its numbers (`data/outputs/07_practice.jsonl`) and the write-up says how many were tried.
- 2026-12-29, step 7, Shreya's cost: distance to the in-between shape after the plan + 2 cm times the chance of a fall + 0.01 cm a pull. Shreya chose 2 cm (a fallen pot is about as bad as one never started: the median start is 2.15 cm from the finished shape), and took Claude's suggestions for the rest: closeness to the in-between shape, not the finished one, because the steps are what is tested; no extra strictness early in the throw; a small price a pull, which replaces the stall rule (the old script quit at 0.02 cm); no term for unfamiliar pulls yet.
  Not blind: these sizes come from step 5's 48 throws, all routes pooled (a pull gains 0.033 cm on pots that held, 1 in 286 ends in a fall, 0.31% in the first half of the moves and 0.40% in the second), and the same 48 throws are used again for the comparison.
  Tries, fixed before any of them ran: a fall worth 2, 5 and 9 cm on the 16 practice throws in the ring model. Picked by success over all four routes together (64 throws); within three throws of each other, the one with fewer falls. The old script on the same throws, ring model: 83% held, 0.503 cm on held pots, 56 pulls. Then a few practice throws in MuJoCo, then Shreya freezes it.
- 2026-12-29, step 7, first three tries on the practice throws (ring model, 64 throws each). Success with a fall worth 2, 5 and 9 cm: 14, 11 and 8 of 64; none fell. By the rule 2 cm is best of the three, but the old script has 20 of 64 there (11 fell). The planner stops early: 0.65, 0.77 and 0.88 cm off on held pots, 34, 27 and 22 pulls a throw.
  A fault in how these tries are scored: in the ring model a pot falls only above a chance of about 38%, so every smaller risk is free there, which flatters whoever takes many. With every pull's chance counted, stands and success: 2 cm 88% and 19%, 5 cm 94% and 16%, 9 cm 96% and 12%, old script 55% and 18%, only closeness (made up) 33% and 22%. Both scores are given from now on. This second one was added after seeing the first.
  Is the model's chance of a fall right? On potters left out of the fit (4,258 pulls) yes: it says 7.6% on average and 7.2% fell, and it fits in every band. On whole scripted throws it says 2.3% a pull and 0.4% fell (5 of 1,314), so there it is too high; five falls are too few to correct it. It also gives the old script 55% standing here, against 80% in step 5's MuJoCo throws.
  Two more tries, added after seeing these: a fall worth 0.5 and 1 cm. Then the best goes to a few practice throws in MuJoCo, which also shows whether the chances are too high for the planner's own pulls. Tries so far: 5.
- 2026-12-29, step 7, all five tries (ring model, 64 practice throws each). Success as first scored, and with every risk counted: a fall worth 0.5 cm 36% and 27%, 1 cm 28% and 23%, 2 cm 22% and 19%, 5 cm 17% and 16%, 9 cm 12% and 12%; old script 31% and 18%. Stands with every risk counted: 73, 82, 88, 94, 96%; old script 55%. By the rule 0.5 cm is best (23 of 64 against 18 and 14). It is the lowest value tried, and the first score keeps rising below it (the made-up closeness-only cost: 53%), because small risks are free there; the second score does not (22%). The rule as written is therefore weak at that end, and Shreya has not chosen yet.
  Next, fixed before it runs: 0.5 cm in MuJoCo on four practice throws, one of each kind (355 bowl 2.25 kg, 9 cylinder 0.75, 525 sphere 2.25, 627 vase 0.75; of the two weights the quicker mix to simulate), all four routes, 16 runs. Asked of it: does a pull land where the ring model said, and do pots fall as often as it said? Its chances are summed over the pulls really made. If so few fall that this would happen less than 5% of the time with its chances right, they are too high for the planner's own pulls and a correction goes to Shreya; otherwise nothing changes. 16 runs cannot rank the routes and will not be used for that.
- 2026-12-30, step 7, 0.5 cm in MuJoCo, 16 practice runs (four throws, four routes; stopped once by the two-hour limit and carried on from the saved pulls), 1,027 pulls. Nothing changes by the rule fixed before: 1 pot fell, the ring model said 4.6, and one or none would happen 5.3% of the time with its chances right (the limit was 5%). So close to the limit that its chances are probably somewhat high; they are left as they are.
  A pull lands 0.012 cm from where the ring model said (median) and gains 0.050 cm where it said 0.039. 10 of 16 succeed, held pots end 0.38 cm off, 64 pulls a run. The pot that fell (525, potter's steps) fell on a 1.6 cm move, the largest allowed, that the ring model gave an 11% chance of a fall, after a wobble of 7.6 mm. Wobble reached 9.9 mm on a pot that held (355, lowest stress); the ring model cannot see it.
  37 minutes of computing a run, so the 192 runs of the comparison take about 30 hours here. The value of a fall is Shreya's to choose before they start; after that the cost is frozen.
- 2026-12-30, step 7, the cost is FROZEN by Shreya at 0.5 cm for a fallen pot and 0.01 cm a pull (`src/wheel/cost.py`, hash b1272f; the test run refuses any other). Not blind: 0.5 cm is the best of five values on 16 practice throws, and Shreya saw those tables and the 16 MuJoCo practice runs first. None of them is a test throw.
  The comparison, fixed before its first pull (`scripts/07_plan.py test`, then `compare`): step 5's 48 throws, all four routes, MuJoCo, scored as in step 5 (success within the potters' own tolerance, collapse next to it, 95% bootstrap over the 12 potters).
  Main question: success with the potter's steps minus evenly spaced (b), lowest stress (c) and straight (a). The potters' steps count as better than a route only if the interval leaves out zero. If it takes in zero for b or c, where step 5 showed a lead, that lead is reported as not holding with a robot that plans; if it holds, step 5's doubt about the script quitting early is answered.
  Second question: planner minus script on the same throws, each route and all together. Wobble, finger force and when pots fall are reported, not tested.
  No table before all 192 runs are done: `compare` refuses, and until then only the count is looked at. Same limits as step 5: differences under about 15 to 20 points cannot be seen, and the planner's fall chances come from a ring model that cannot see wobble.
- 2026-12-30, step 7, a bug in `scripts/07_plan.py`, found and fixed with 105 of 192 runs done. In run 59 d the planner made no pull at any step, which it may; the line that writes a run down needed at least one pull and stopped with an error. The other runs went on, but none was written down for 85 minutes. Nothing was lost: 11 finished runs were read back from their saved pulls.
  The fix: a run without pulls is written down like any other, and one broken run no longer stops the rest and is named. The planner and the cost are untouched (hash b1272f). Checked: four finished runs come out exactly as written before; a new test makes a throw without pulls; the final table takes such a run (tried on step 5's own results).
  Seen by accident: that 59 d made no pulls, and that 732 a and 732 c made one each. No other result was looked at. Runs without pulls count as they end: not a collapse, and a success only if the first shape was already inside the potter's tolerance. How many there are is reported with the results.
- 2026-12-31, step 7, the planner's comparison is done: 192 of 192 runs, 48 throws, 12 training potters, frozen cost b1272f (`data/outputs/07_plan.jsonl`, table by `scripts/07_plan.py compare`). About 90 hours of computing, local only. Test potters not opened.

  | Route | Success | Collapse | Error of held, cm | Height of held | Script's success / collapse (step 5) |
  |---|---|---|---|---|---|
  | d potter's steps | 52% (25 of 48) | 10% (5) | 0.302 | 0.83 | 60% / 27% |
  | b evenly spaced | 44% (21) | 15% (7) | 0.392 | 0.79 | 35% / 17% |
  | c lowest stress | 38% (18) | 12% (6) | 0.401 | 0.77 | 35% / 12% |
  | a straight | 23% (11) | 21% (10) | 0.543 | 0.72 | 31% / 25% |

  Main question, by the rule fixed before. Potter's steps minus evenly spaced: +8 points (-4 to +21). It takes in zero, so step 5's lead over evenly spaced steps (+25) does NOT hold with a robot that plans. Minus lowest stress: +15 (+2 to +29), holds. Minus straight: +29 (+17 to +42), holds. Collapse: no difference shown (-4, -2 and -10 points, all intervals take in zero).
  Second question, planner minus script. Success: no difference shown, all routes -2 points (-8 to +5). Collapse: fewer falls on the potter's steps, -17 points (-27 to -6); not shown on the others or on all together, -6 (-12 to +1).
  Checks added after seeing the table. The lead over lowest stress is fragile: 10 throws against 3, five potters for it and one against, leaving out one potter makes the interval take in zero in 5 of 12 cases, and a sign-flip test over potters gives p = 0.13. The lead over straight is solid (12 of 12, p = 0.008). Step 5's other scores still favour the potter's steps over evenly spaced (success with height within 10%: +15, +6 to +23; error where both held: -0.13 cm, -0.28 to -0.01), but they were not the main question and do not replace it.
  When pots fall: 28 falls in 8,116 pulls, half of them on the first pull. The planner's own chances added up to 79 falls, so it is too careful with small risks: 6,398 pulls with a chance under 1% added up to 24, and none fell. With a fall worth only 0.5 cm it also gambles: 27 pulls with a chance over 20%, 9 fell. Falls did not follow large wobble (1 fall in the 408 pulls made after more than 6 mm).
  On the potter's steps the planner drops fewer pots than the script but ends further from the shape (0.299 against 0.182 cm on the 35 throws both held). Too much care is a likely reason; it is not tested.
  One run made no pulls (59 d, not a success). Held pots, planner | script: wobble 4.7 | 5.0, 3.5 | 3.6, 3.4 | 3.6, 3.3 | 4.1 mm and force 157 | 159, 116 | 110, 128 | 117, 155 | 140 for d, b, c, a.
  Same limits as step 5. Half of the script's throws were made on the Mac with a slightly looser bowl check, all of the planner's here.
