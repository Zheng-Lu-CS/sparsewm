# Slot Final Memory Ablation

| run | mode | val feature | rollout 10 | delta rollout10 | memory effective | NaN/OOM |
|---|---|---:|---:|---:|---|---|
| slot_final_latent_memory_pong | init_Sg | 0.04378899931907654 | 0.175801083445549 | 0.11358646303415298 | false | no |
| slot_final_latent_memory_pong | normal | 0.027713394723832607 | 0.06221462041139603 | 0.0 | false | no |
| slot_final_latent_memory_pong | shuffle_S | 0.028599909972399473 | 0.0650634691119194 | 0.0028488487005233765 | false | no |
| slot_final_latent_memory_pong | shuffle_Sg | 0.029400717467069626 | 0.0685330182313919 | 0.00631839781999588 | true | no |
| slot_final_latent_memory_pong | shuffle_g | 0.02842865791171789 | 0.06555857509374619 | 0.0033439546823501587 | false | no |
| slot_final_latent_memory_pong | zero_S | 0.03258645348250866 | 0.08570139855146408 | 0.023486778140068054 | false | no |
| slot_final_latent_memory_pong | zero_Sg | 0.04378924518823624 | 0.17563340067863464 | 0.11341878026723862 | true | no |
| slot_final_latent_memory_pong | zero_g | 0.039530523121356964 | 0.14091861248016357 | 0.07870399206876755 | false | no |
| slot_final_latent_memory_seaquest | init_Sg | 0.1608436219394207 | 0.3376246392726898 | 0.3356784969801083 | false | no |
| slot_final_latent_memory_seaquest | normal | 0.0003508975569275208 | 0.0019461422925814986 | 0.0 | false | no |
| slot_final_latent_memory_seaquest | shuffle_S | 0.00035222501173848286 | 0.0019485558150336146 | 2.4135224521160126e-06 | false | no |
| slot_final_latent_memory_seaquest | shuffle_Sg | 0.0003518586017889902 | 0.001948890625499189 | 2.748332917690277e-06 | false | no |
| slot_final_latent_memory_seaquest | shuffle_g | 0.0003519578676787205 | 0.0019473277498036623 | 1.1854572221636772e-06 | false | no |
| slot_final_latent_memory_seaquest | zero_S | 0.02268780767917633 | 0.07342252135276794 | 0.07147637906018645 | false | no |
| slot_final_latent_memory_seaquest | zero_Sg | 0.16065210103988647 | 0.33734649419784546 | 0.33540035190526396 | true | no |
| slot_final_latent_memory_seaquest | zero_g | 0.1281728446483612 | 0.28428274393081665 | 0.28233660163823515 | false | no |
| slot_final_structural_prior_latent_memory_pong | init_Sg | 0.04571573995053768 | 0.12477325648069382 | 0.0650634914636612 | false | no |
| slot_final_structural_prior_latent_memory_pong | normal | 0.02880530571565032 | 0.05970976501703262 | 0.0 | false | no |
| slot_final_structural_prior_latent_memory_pong | shuffle_S | 0.029675135388970375 | 0.0634426400065422 | 0.0037328749895095825 | false | no |
| slot_final_structural_prior_latent_memory_pong | shuffle_Sg | 0.030903274193406105 | 0.06848841905593872 | 0.008778654038906097 | true | no |
| slot_final_structural_prior_latent_memory_pong | shuffle_g | 0.029869697522372007 | 0.06361939758062363 | 0.003909632563591003 | false | no |
| slot_final_structural_prior_latent_memory_pong | zero_S | 0.034126908518373966 | 0.0811971127986908 | 0.021487347781658173 | false | no |
| slot_final_structural_prior_latent_memory_pong | zero_Sg | 0.04569677356630564 | 0.12480060011148453 | 0.0650908350944519 | true | no |
| slot_final_structural_prior_latent_memory_pong | zero_g | 0.040401688776910305 | 0.1166081577539444 | 0.056898392736911774 | false | no |
| slot_final_structural_prior_latent_memory_seaquest | init_Sg | 0.022668197751045227 | 0.06738889217376709 | 0.0646688409615308 | false | no |
| slot_final_structural_prior_latent_memory_seaquest | normal | 0.00010414054850116372 | 0.002720051212236285 | 0.0 | false | no |
| slot_final_structural_prior_latent_memory_seaquest | shuffle_S | 0.00010414587814011611 | 0.002720048651099205 | -2.561137080192566e-09 | false | no |
| slot_final_structural_prior_latent_memory_seaquest | shuffle_Sg | 0.00010412758274469525 | 0.0027200705371797085 | 1.932494342327118e-08 | false | no |
| slot_final_structural_prior_latent_memory_seaquest | shuffle_g | 0.0001041326904669404 | 0.0027200239710509777 | -2.7241185307502747e-08 | false | no |
| slot_final_structural_prior_latent_memory_seaquest | zero_S | 0.0010171444155275822 | 0.0037259652744978666 | 0.0010059140622615814 | false | no |
| slot_final_structural_prior_latent_memory_seaquest | zero_Sg | 0.022627501748502254 | 0.06731163710355759 | 0.0645915858913213 | true | no |
| slot_final_structural_prior_latent_memory_seaquest | zero_g | 0.01971251145005226 | 0.06727703660726547 | 0.06455698539502919 | false | no |

`memory_effective_flag=true` only when `zero_Sg` or `shuffle_Sg` worsens rollout_10 by more than 10% relative to normal.
