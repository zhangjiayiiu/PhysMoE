# Method-to-Code Mapping

This repository treats the paper Method as the source of truth. The implementation follows the equations in order.

| Paper quantity / operation | Implementation |
|---|---|
| $\widetilde{X}_{t,c}=\gamma_c(X_{t,c}-\mu_c)/\sigma_c+\beta_c$ | `RevIN.normalize` |
| $X_{ex}^{(\Delta)}$ | `MutationAwareMeteorologicalEncoder.difference` |
| $X_{ex}^{(\mu)}$ with replication padding | `MutationAwareMeteorologicalEncoder.trend` |
| $E_{en}=\operatorname{Linear}_{en}(X_{en})$ | `endogenous_projection` |
| $E_{ex}=\operatorname{Linear}_{ex}([X_{ex}\|\Delta\|\mu])$ | `exogenous_projection` |
| Patch construction and $Z$ projection | `PatchEncoding` |
| $G=\operatorname{Softmax}((\operatorname{ReLU}(Z_{ex}W_1+b_1)W_2+b_2)/\tau)$ | `PhysicsGuidedDynamicRouter` |
| SSE endogenous self-attention | `SteadyStateExpert` |
| MVE weather self-attention | `MeteorologicalVolatilityExpert.weather_self_attention` |
| MVE power-query / weather-key-value cross-attention | `weather_power_cross_attention` |
| Expert weighted fusion | `PhysMoE.forward: fused` |
| $W_{out}\operatorname{vec}(O)+b_{out}$ | `output_projection` |
| $W_{sc}\widetilde{x}_{en}+b_{sc}$ | `linear_shortcut` |
| inverse RevIN | `RevIN.denormalize_target` |
| optional capacity/night loss | `PhysMoELoss` |

The default `patch_len=1` and `stride=1` reproduce the paper's time-aligned token setting, so $N_p=L$. Changing these values is supported but constitutes a different experimental setting and requires regenerating routing and attention figures.
