# Data interface

The prepared interaction splits use the following directory names and behavior
column order:

| Launcher name | Data directory | Behavior column order |
| --- | --- | --- |
| KuaiSAR | `KUA_real_time` | click, like, follow, forward |
| KuaiRand | `KuaiRand_Pure_real_time_no_target_leak` | click, like, comment-or-follow, forward |
| QK-Article | `Tenrec_QK_article_order_no_target_leak` | click, read, like, share, follow, favorite |

For every dataset provide:

```text
data/<data-directory>/train.txt
data/<data-directory>/valid.txt
data/<data-directory>/between_val_test.txt
data/<data-directory>/test.txt
```

Rows contain comma-separated fields:

```text
user_id,item_id,behavior_1,...,behavior_B,YYYY-MM-DD HH:MM:SS
```

Use numeric users and items and consistent multi-hot feedback vectors.
The loader preserves file order, remaps item identifiers and ignores all-zero
behavior rows. The intervening split can be empty but must exist. Validation
uses training history; test uses training, validation and intervening
interactions. KuaiRand's comment-or-follow indicator is the logical OR of the
two source behaviors. Times are parsed as UTC. In QK-Article the time coordinate
is constructed using a duration proxy, not an observed wall-clock timestamp.

The reproduction launcher validates all four files against
[`config/data_sha256.json`](../config/data_sha256.json). Preserve line endings
and file bytes when transferring the prepared splits. The first training run
can create `co_occur_matrix.pkl` and `behavior_freq_dict.pkl`; these are derived
caches, not inputs supplied with the repository. If input splits change,
regenerate the caches.

## Original data sources

| Dataset | Source paper and official data/project | License indicated by source records |
| --- | --- | --- |
| KuaiSAR | Sun et al., *KuaiSAR: A Unified Search And Recommendation Dataset*, CIKM 2023; [data](https://zenodo.org/records/8181109) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| KuaiRand | Gao et al., *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos*, CIKM 2022; [data](https://zenodo.org/records/10439422) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| QK-Article | Yuan et al., *Tenrec: A Large-scale Multipurpose Benchmark Dataset for Recommender Systems*, NeurIPS 2022; [project](https://github.com/yuangh-x/2022-NIPS-Tenrec) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

The original dataset licenses apply to the processed splits. The repository
uses the prepared splits rather than the original dataset archives.
