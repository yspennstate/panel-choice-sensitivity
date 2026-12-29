(* Two observations, equal weights. One shared baseline a, personalized weights u, v.
   Forecast normalizers are 1+u and 2-v. Require their geometric mean to reach 7/4.
   No medical data, keys or service access in this file. *)
With[{domain = 0 <= a <= 1 && 0 <= u <= 1 && 0 <= v <= 1,
      target = 16 (1 + u) (2 - v) >= 49,
      cost = (Abs[u - a] + Abs[v - a])/2},
 {MinValue[{cost, domain && target}, {u, v, a}, Reals],
  Reduce[Exists[{u, v, a}, domain && target && cost < 1/4], {}, Reals],
  Simplify[{target, cost} /. {a -> 1/2, u -> 3/4, v -> 1/4}]}]
