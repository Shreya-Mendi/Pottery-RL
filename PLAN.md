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
