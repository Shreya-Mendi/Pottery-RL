"""The planner's cost. The choices in it are Shreya's (PLAN.md log, 29 and 30 Dec 2026). FROZEN on 30 Dec 2026, before the 48 test throws: scripts/07_plan.py refuses to make them if this file changes.

Before every pull the planner (plan.py) makes up 144 short plans of three pulls, tries each in the ring model and asks cost() which it likes best. LOWER IS BETTER. Only the first pull of the best plan is made, then it plans again.
"Make no more pulls in this step" is always one of the plans, so the cost also decides when the robot moves on.

x holds one row per plan and one column per moment: column 0 is the pot now, column 1 after the plan's first pull, and so on to the last, [:, -1].

    x.err        cm between the pot and the in-between shape it is working on
    x.err_end    cm between the pot and the finished shape
    x.height     pot's height over the height of the in-between shape (1 = there)
    x.stands     chance the pot is still standing, 1 now and falling with every pull. From the ring model, a poor judge of collapses: it found 4 of 9 real ones
    x.strange    0 to 1, how unlike anything the ring model was fitted on the pull is. Usually .02 to .2; higher means: do not believe the other numbers much
    x.wall       thinnest wall over the target's wall there (1 = as the target, below 1 = thinner than it should be; early in a throw usually about 1.3)
    x.move_cm    largest radius change the pull asks for, cm (0 now)
    x.pinch      pinch over the target wall (1 = exactly the target, smaller squeezes harder; 1 when no pull is made)
    x.pulls      pulls made so far in this step
one number per plan:
    x.step, x.steps     which in-between shape this is (1, 2, ...) and how many there are
    x.made              share of the shapes already done when this one started, 0 at the start of the throw (step 5: the potter's steps fell mostly early)
"""


FALL = 0.5       # cm of error that one fallen pot is worth. Best of .5, 1, 2, 5 and 9 on the practice throws
PULL = 0.01      # cm a pull must gain to be worth making; this decides when the robot moves on


def cost(x):
    """Distance to the in-between shape after the plan, plus the chance of a fall, plus a small price per pull. All in cm."""
    return x.err[:, -1] + FALL * (1 - x.stands[:, -1]) + PULL * (x.pulls[:, -1] - x.pulls[:, 0])
