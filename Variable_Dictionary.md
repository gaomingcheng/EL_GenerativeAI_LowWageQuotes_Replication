## Variable dictionary

| Variable | Dataset | Definition | Source |
|---|---|---|---|
| id | All datasets | Firm identifier | Prepared data |
| year | liepin_posting | Calendar year | Constructed |
| quarter_n | All datasets | Quarter index: 3=2022Q3 through 11=2024Q3 | Constructed |
| salary | Posting datasets | Log of one plus the arithmetic midpoint of the two monthly quotes | Liepin |
| average_wage_level | liepin_posting | Winsorised average monthly wage in levels | Liepin |
| highest_salary | liepin_posting | Log of one plus the winsorised upper monthly quote | Liepin |
| lowest_salary | liepin_posting | Log of one plus the winsorised lower monthly quote | Liepin |
| wage_spread | Posting datasets | Log of one plus the upper quote minus log of one plus the lower quote | Constructed |
| exposure | liepin_posting | Occupation-level GenAI exposure index | Task-based occupation exposure series |
| post2 | liepin_posting | Indicator equal to one from 2023Q3 | Constructed |
| treatmentq_ie | All datasets | Post indicator multiplied by occupation-level GenAI exposure | Constructed |
| id_class2 | Posting datasets | Occupation-class identifier | Prepared data |
| city_id | Posting datasets | City identifier | Prepared data |
| city_rank | liepin_posting | Tier-1 city indicator | Constructed |
| industry4n | All datasets | Four-digit industry identifier | Prepared firm data |
| industry_1n | liepin_posting | One-digit industry identifier | Prepared firm data |
| industry_2n | liepin_posting | Two-digit industry identifier | Prepared firm data |
| industry_3n | liepin_posting | Three-digit industry identifier | Prepared firm data |
| t2pre6 | liepin_posting | Quarter-specific exposure interaction | Constructed |
| t2pre5 | liepin_posting | Quarter-specific exposure interaction | Constructed |
| t2pre4 | liepin_posting | Exposure interaction for 2022Q3 | Constructed |
| t2pre3 | liepin_posting | Exposure interaction for 2022Q4 | Constructed |
| t2pre2 | liepin_posting | Exposure interaction for 2023Q1 | Constructed |
| t2current | liepin_posting | Exposure interaction for 2023Q3 | Constructed |
| t2post1 | liepin_posting | Exposure interaction for 2023Q4 | Constructed |
| t2post2 | liepin_posting | Exposure interaction for 2024Q1 | Constructed |
| t2post3 | liepin_posting | Exposure interaction for 2024Q2 | Constructed |
| t2post4 | liepin_posting | Exposure interaction for 2024Q3 | Constructed |
| treatment_high | liepin_posting | Post indicator multiplied by above-median exposure indicator | Constructed |
| exposure_gpt_dwa | liepin_posting | Alternative GPT-4-based exposure interacted with post | Constructed |
| exposure_claude_dwa | liepin_posting | Alternative Claude-4-based exposure interacted with post | Constructed |
| exposure_gpt_future | liepin_posting | Alternative future GPT-based exposure interacted with post | Constructed |
| exposure_claude_fu | liepin_posting | Alternative future Claude-based exposure interacted with post | Constructed |
| treatment_aioe2 | liepin_posting | US occupational AI exposure instrument interacted with post | Felten, Raj, and Seamans (2021) |
| treatmentq_gpt | liepin_posting | Additional GPT exposure control interacted with post | Constructed |
| traditional_ai_exposure | liepin_posting | Traditional-AI occupational exposure | Prepared research variable |
| covid_exposure | liepin_posting | Occupation-level pandemic exposure control | Prepared research variable |
| part_time | liepin_posting | Part-time indicator; missing identifies full-time observations | Liepin |
| gig_work | liepin_posting | Gig-work indicator | Constructed |
| masters_phd | liepin_posting | Indicator for master/PhD requirement | Constructed |
| total_skills4 | liepin_posting | Count of soft-skill requirements | Constructed |
| exp_5_below | liepin_posting | Indicator for experience requirement of five years or less | Constructed |
| exp_5_10 | liepin_posting | Indicator for experience requirement of five to ten years | Constructed |
| exp_10_above | liepin_posting | Indicator for experience requirement above ten years | Constructed |
| routine_cognitive | Posting and firm datasets | Routine cognitive task indicator | Prepared classification |
| nonroutine_cognitive | Posting and firm datasets | Non-routine cognitive task indicator | Prepared classification |
| routine_physical | Posting and firm datasets | Routine physical task indicator | Prepared classification |
| nonroutine_physical | Posting and firm datasets | Non-routine physical task indicator | Prepared classification |
| log_routine_cog_postings | liepin_firm_quarter | Log firm-quarter routine cognitive posting count | Constructed |
| log_nonroutine_cog_postings | liepin_firm_quarter | Log firm-quarter non-routine cognitive posting count | Constructed |
| log_routine_phys_postings | liepin_firm_quarter | Log firm-quarter routine physical posting count | Constructed |
| log_nonroutine_phys_postings | liepin_firm_quarter | Log firm-quarter non-routine physical posting count | Constructed |
| job_posting | liepin_firm_quarter | Log firm-quarter total postings | Constructed |
| full_time | listed_posting | Full-time indicator | Prepared listed-firm posting data |
| lower_wage_level | listed_posting | Winsorised lower monthly wage bound in levels | Prepared data |
| upper_wage_level | listed_posting | Winsorised upper monthly wage bound in levels | Prepared data |
| rd_int | listed_firm_quarter | R&D intensity | Listed-firm reports |
| patent | listed_firm_quarter | Log invention patent count | Listed-firm reports |
| manage | listed_firm_quarter | Log management efficiency | Listed-firm reports |
| labor | listed_firm_quarter | Log labour productivity | Listed-firm reports |
| TFP_OP | listed_firm_quarter | Olley-Pakes total factor productivity estimate | Listed-firm reports |

