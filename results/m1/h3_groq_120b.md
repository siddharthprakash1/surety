# H3: h3_groq_120b

## h3_groq_120b.jsonl

setup: {"model": "openai/gpt-oss-120b", "reasoning": "low", "params": {"reasoning_effort": "low"}, "json_mode": true, "max_tokens": 1024, "eps": 0.1}

| cond | n | acc | abstain | unparsed | fallback | acc_given_answer | acc_gold_in_set | prompt_tok | completion_tok | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 99 | 0.586 | 0.051 | 0.000 | 0.000 | 0.617 | 0.662 | 1710 | 71 | 1072 |
| set | 99 | 0.566 | 0.071 | 0.000 | 0.000 | 0.609 | 0.700 | 1366 | 72 | 1048 |

gold_in_set (LAC coverage on the H3 sample): 0.808; paired n=99; action_prediction n=50, element_grounding n=49
both answered n=90: acc full 0.611 / set 0.622; discordant full-only 7 / set-only 8; exact McNemar p=1.000

set, then the full list on NONE or no id (as live): n=99, asked again 0.071; acc full 0.586 vs set 0.596 (diff +0.010, 95% CI -0.061 to +0.091; full-only 7 / set-only 8, exact McNemar p=1.000); tokens per step full 1781 vs set 1680 (-5.7%, 95% CI -16.8% to +6.4%)


## h3_0.1b.jsonl on the same ids

setup: not recorded in the rows

| cond | n | acc | abstain | unparsed | fallback | acc_given_answer | acc_gold_in_set | prompt_tok | completion_tok | latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 95 | 0.326 | 0.053 | 0.368 | 0.105 | 0.564 | 0.342 | 1700 | 231 | 9543 |
| set | 95 | 0.189 | 0.063 | 0.579 | 0.116 | 0.529 | 0.228 | 1371 | 238 | 8049 |

gold_in_set (LAC coverage on the H3 sample): 0.832; paired n=95; action_prediction n=45, element_grounding n=50
both answered n=26: acc full 0.654 / set 0.500; discordant full-only 5 / set-only 1; exact McNemar p=0.219

set, then the full list on NONE or no id (as live): n=95, asked again 0.642; acc full 0.326 vs set 0.337 (diff +0.011, 95% CI -0.053 to +0.074; full-only 5 / set-only 6, exact McNemar p=1.000); tokens per step full 1931 vs set 2921 (+51.3%, 95% CI +36.1% to +64.6%)

