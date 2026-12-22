# Does the price association matter?

**Exploratory addition on 22 December 2026.** I chose this test after seeing
the seed 42 results, before fitting the placebo. The original comparisons
and all main results remain unchanged. A small opt-out frequency can itself
help predict rare events. A constant surface passes both shape checks.

Re-create every QRUM training table, fees and labels from its original seed.
Use a separate random stream to shuffle the 50 labels within each synthetic
table before splitting. This holds each full table's opt-out count fixed,
although the support count can change. Keep the initial network, support
lengths, optimizer and training steps matched. At evaluation, both networks
see identical, **unshuffled** survey contexts and targets. This differs from
the main test that shuffles real context labels at inference.

Compare log loss, the two violation rates and the mean high–high minus
low–low opt-out forecast over the same 25 contexts in each survey.
A large positive gap shows fee sensitivity on that grid. Some corners
are hypothetical. A grid cannot prove rationality, and a larger response
need not improve prediction. This control removes any within-table price
signal, including ordinary statistical dependence. It cannot isolate the
contribution of economic theory relative to other monotone priors.
