# Why could the objectives agree?

This is a diagnostic on the same development trajectories. The archived results for observed training and DP are known. Both new sets of imitation fits are still incomplete. Compare the two bounded forecasts with the unpruned A6 forecast at deployment. Keep the plans, recent observations, horizons and normalization fixed. For observed-policy forecast O, imitation-policy forecast I, full-prefix forecast F and measured future Y, decompose squared-error differences as

    MSE(O,Y) − MSE(I,Y)
      = MSE(O,F) − MSE(I,F) + 2 mean((O − I)(F − Y)).

Check the identity on each episode and horizon, and report paired intervals for both contributions. This separates two explanations. If the full model has large error but its residual is nearly orthogonal to the difference between the two bounded forecasts, it need not change their ranking. If the second term reverses the first, closeness to the full forecast can favor the wrong bounded policy. Successful optimization of these objectives on training inputs does not guarantee their ordering under a longer evaluation history. Full-prefix forecasts here are diagnostic only and charge extra evaluation calls. They are never sent to the deployed selectors.
