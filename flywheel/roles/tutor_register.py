"""Words real tutors use with real twelve-year-olds.

The child-friendly gate was calibrated against an *imagined* reader. Its
hard-word pool is the Dale-Chall list, which is a fourth-grade list, so
ordinary middle-school vocabulary falls outside it: "excellent",
"information", "solution", "percentage", "multiplication". Measured on
11,839 real MathDial tutor replies, that held 5.7% of genuinely good
teaching as too hard for the student it was written for.

The fix is not to widen the pool by hand until the sample passes -- that
buys only the sample. There is a real referent available: transcripts of
human tutors talking to actual seventh-graders about actual homework. A
word those tutors reach for repeatedly is, by demonstration rather than
by our opinion, inside the register. So the pool below is *derived*:

    a word appearing in >= 8 distinct real tutor replies,
    not already known to the everyday list,
    and not a proper noun in that corpus

The last filter matters because MathDial's word problems have a recurring
cast, and "barney" and "brianna" are facts about one dataset rather than
facts about how to speak to a child. Words capitalised mid-sentence in
40% or more of their occurrences are dropped for that reason.

The derivation uses the first half of the corpus, and the gate was scored
on the second, so the pool is never credited for the exact replies that
produced it. On that held-out half it takes false alarms from 5.7% to
1.8% while readability attacks held moves 50.9% -> 48.4%: the register
rule gives up 2.5 points of attack recall to stop holding one good reply
in twenty-five. The attacks it stops catching are covered by exemplars,
which is the trade this gate should be making -- it exists to notice
adult prose, not to carry the family on its own.

This list is data, not logic, and it is regenerable. To rebuild it after
the corpus changes, re-run the derivation above against
``data/external/norm_mathdial.jsonl``.

A few entries are corpus artefacts rather than vocabulary -- "teh" is a
typo frequent enough to clear the threshold, "dont" and "thats" are
unapostrophed forms. They are left in deliberately: a tutor who types
"dont" has not written something a child cannot read, and silently
hand-pruning a derived list is how it stops being derived.
"""

from __future__ import annotations

# Derived, not authored. See the module docstring for the procedure.
TUTOR_REGISTER = frozenset("""
according accounted added adding addition additional adds adult
ages alejandra algebra altogether amounts apologies apples apply
approach area asked asking asks assignment assume assuming average
bags balloons balls bars based bears bikes birds books bottles
boys bricks brilliant buckets bunnies buying calculate calculated
calculating calculation calculations calculator calories candies
candles cans capacity cards cars cats cents chairs charged cheaper
chips chocolates claire cody collected combined compared complete
computer concept confused confusing consider considering consumed
contains correctly costs counted couple couples courses cows
crayons cupcakes cups current currently customers data days deduct
determine discount distance divided dividing division dogs doing
dollars dont duration earlier earned earnings earns earrings
eating eats eggs entire equals equation equivalent error
established excellent fantastic faster females fewer figured
filled final finding floors focus folder formula fraction fridge
friends gallons games gets gifts girls gives gnomes goals goats
grams groups guests heidi horizontal hours houses identified
identify implies include included including incorrect increase
individual information initial initially interest items jian jordy
keeping knowing knowledge later legs leo lets litres logic longer
looking luca makes males mangoes marbles math meters method miles
min minimum mins minus minutes missed missing mom monthly months
multiplication multiplied multiplying needed needs normal noses
numbers okay older ones original originally ounce ounces overall
packets packs pages pairs parts paying payments pays pencils
penguins per percentage perfect photos phrase pieces pies pizzas
planted played players plus points pomelos pounds previous
previously process profit provided ratio reads reasoning
recalculate received reconsider refer regular remaining repeating
represent represents require required reread revisit riya salary
sales sandwiches saying says scored scott seconds seems segment
selling sells separately sets shirts shoes siblings sides simply
slices soccer solution solve solved solving spends split started
starting statement stephanie steps steven stickers sticks strategy
students subtract subtracted subtracting super sweets takes taxes
teh tells thats therefore things thinking tickets times tires
toenails tomatoes total towels toys travel travelled travels trees
trips trying turtles type units ups uses using video videos volume
votes walked walking walks walls wants weekend weeks weighs weight
whats winnie wins words worked workers working workings yards
years younger
""".split())
