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
