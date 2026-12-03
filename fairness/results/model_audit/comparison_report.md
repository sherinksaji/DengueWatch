# DengueWatch model and prior-week baseline: 2018–2019

Across 1,940 candidate area-weeks and 83 weeks, there were 102 new hotspots. The model caught 64 (62.7%) and the prior-week top-five rule caught 58 (56.9%). Both missed 28 of the same hotspots. Each method issued exactly five alerts per candidate week.

**Regions.** North-East had the lowest model recall: model 4/11 (36.4%); baseline 4/11 (36.4%). Both methods missed 7 of the same hotspots there. The group has fewer than 20 new hotspots and is too small to judge.

**Historical burden.** Low-burden areas: model 9/18 (50.0%); baseline 10/18 (55.6%). The model is more than 10 percentage points below its overall recall here; the baseline is no more than 10 percentage points below its own overall recall. The group has fewer than 20 new hotspots and is too small to judge.

**Estate groups.** Mainly private: model 8/12 (66.7%); baseline 6/12 (50.0%). The group has fewer than 20 new hotspots and is too small to judge. The groups are planning-area classifications based on the supplied draft and the task owner’s nine specified mainly private areas; they do not imply that every address within an area has that housing type.

**Interpretation.** No group met the more-than-10-percentage-point flag with at least 20 new hotspots, so these results do not establish that any group is under-served. A shared miss or gap is useful evidence for investigation, but it does not establish that the data rather than the model caused the difference. Differences may reflect several factors. A group is flagged when model recall is more than 10 percentage points below overall; groups with fewer than 20 new hotspots are marked too few to judge.

**Method.** Every validation prediction is an existing new-hotspot candidate. The rule ranks those same candidates by `n_localities` from target week minus seven days, descending, and breaks ties alphabetically by planning-area name. `n_localities` counts case locations, not individual cases. Exactly five candidates are alerted even when some selected counts are zero. The fifth-place cutoff was tied in 72 of 83 weeks and was zero in 70 weeks. Burden uses 2014–2017 and outcomes use 2018–2019; the 2020 test year is not evaluated.
