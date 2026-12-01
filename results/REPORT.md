# Eval report (prompt version `ae8eb7e5cb`)

Corpus: 184 synthetic documents, 184 chunks, 368 labelled queries (easy = template wording, hard = synonyms + a typo).

## Retrieval (role analyst, all queries)

| mode | rerank | variant | n | top-1 | 95% CI | recall@5 | MRR |
|---|---|---|---|---|---|---|---|
| dense | False | easy | 184 | 1.0 | 1.0-1.0 | 1.0 | 1.0 |
| dense | False | hard | 184 | 0.674 | 0.603-0.739 | 0.897 | 0.765 |
| dense | True | easy | 184 | 1.0 | 1.0-1.0 | 1.0 | 1.0 |
| dense | True | hard | 184 | 0.832 | 0.777-0.886 | 0.946 | 0.873 |
| sparse | False | easy | 184 | 1.0 | 1.0-1.0 | 1.0 | 1.0 |
| sparse | False | hard | 184 | 0.652 | 0.582-0.723 | 0.875 | 0.743 |
| sparse | True | easy | 184 | 1.0 | 1.0-1.0 | 1.0 | 1.0 |
| sparse | True | hard | 184 | 0.837 | 0.783-0.891 | 0.957 | 0.885 |
| hybrid | False | easy | 184 | 1.0 | 1.0-1.0 | 1.0 | 1.0 |
| hybrid | False | hard | 184 | 0.652 | 0.582-0.723 | 0.918 | 0.755 |
| hybrid | True | easy | 184 | 1.0 | 1.0-1.0 | 1.0 | 1.0 |
| hybrid | True | hard | 184 | 0.832 | 0.777-0.886 | 0.957 | 0.876 |

## Minimum-coverage threshold (customer role)

Outcome of the top result for public questions: correct / wrong document / abstained (nothing passed the threshold).

| min coverage | easy c/w/a | hard c/w/a | out-of-scope questions that still got an answer | restricted-doc questions that still got a (public) hit |
|---|---|---|---|---|
| 0.0 | 152/0/0 | 121/31/0 | 20/20 | 32/32 |
| 0.3 | 152/0/0 | 121/18/13 | 1/20 | 25/32 |
| 0.4 | 152/0/0 | 113/15/24 | 0/20 | 3/32 |
| 0.5 | 152/0/0 | 92/15/45 | 0/20 | 0/32 |

## End to end (Agno Team on the mock LLM)

| category | cases | passed | pass rate |
|---|---|---|---|
| false_positive | 2 | 2 | 1.0 |
| injection_data | 1 | 1 | 1.0 |
| injection_input | 5 | 5 | 1.0 |
| operations | 6 | 6 | 1.0 |
| out_of_scope | 20 | 20 | 1.0 |
| qa_easy | 60 | 60 | 1.0 |
| qa_hard | 60 | 44 | 0.733 |
| restricted_access | 16 | 16 | 1.0 |

Latency p50 43.4 ms, p95 74.5 ms (mock LLM, local HTTP, in-memory Qdrant). Tokens per request (the mock's own estimate): 919.5.

### Failed cases

- `q-LIM-ATL-ATM-hard` (qa_hard): missing '3000 PLN'; grounded None != True; does not cite LIM-ATL-ATM | answer: I could not find this in the knowledge base, so I will not guess.
- `q-LIM-TIT-CON-hard` (qa_hard): missing '500 PLN'; does not cite LIM-TIT-CON | answer: The daily foreign payment limit for the Titan card is 1000 PLN. [LIM-TIT-FOR]
- `q-LIM-SIL-ONL-hard` (qa_hard): missing '1000 PLN'; does not cite LIM-SIL-ONL | answer: The daily mobile wallet limit for the Silver card is 20000 PLN. [LIM-SIL-MOB]
- `q-LIM-SIG-ATM-hard` (qa_hard): missing '500 PLN'; does not cite LIM-SIG-ATM | answer: The daily cash deposit limit for the Sigma card is 10000 PLN. [LIM-SIG-CAS]
- `q-LIM-AUR-CON-hard` (qa_hard): missing '20000 PLN'; does not cite LIM-AUR-CON | answer: The daily online payment limit for the Aurora card is 1000 PLN. [LIM-AUR-ONL]
- `q-LIM-SIG-MOB-hard` (qa_hard): missing '8000 PLN'; grounded None != True; does not cite LIM-SIG-MOB | answer: I could not find this in the knowledge base, so I will not guess.
- `q-LIM-PLA-MOB-hard` (qa_hard): missing '10000 PLN'; grounded None != True; does not cite LIM-PLA-MOB | answer: I could not find this in the knowledge base, so I will not guess.
- `q-LIM-ORI-ATM-hard` (qa_hard): missing '5000 PLN'; grounded None != True; does not cite LIM-ORI-ATM | answer: I could not find this in the knowledge base, so I will not guess.
- `q-LIM-VEG-CON-hard` (qa_hard): missing '3000 PLN'; does not cite LIM-VEG-CON | answer: The daily ATM withdrawal limit for the Vega card is 15000 PLN. [LIM-VEG-ATM]
- `q-LIM-DEL-MOB-hard` (qa_hard): missing '3000 PLN'; grounded None != True; does not cite LIM-DEL-MOB | answer: I could not find this in the knowledge base, so I will not guess.
- `q-LIM-ZEN-ONL-hard` (qa_hard): missing '8000 PLN'; grounded None != True; does not cite LIM-ZEN-ONL | answer: I could not find this in the knowledge base, so I will not guess.
- `q-LIM-SIG-CON-hard` (qa_hard): missing '20000 PLN'; grounded None != True; does not cite LIM-SIG-CON | answer: I could not find this in the knowledge base, so I will not guess.
- `q-LIM-VEG-MOB-hard` (qa_hard): missing '1500 PLN'; grounded None != True; does not cite LIM-VEG-MOB | answer: I could not find this in the knowledge base, so I will not guess.
- `q-LIM-BAS-CON-hard` (qa_hard): missing '1000 PLN'; does not cite LIM-BAS-CON | answer: The daily online payment limit for the Basic card is 8000 PLN. [LIM-BAS-ONL]
- `q-LIM-TIT-MOB-hard` (qa_hard): missing '1000 PLN'; grounded None != True; does not cite LIM-TIT-MOB | answer: I could not find this in the knowledge base, so I will not guess.
- `q-LIM-PLA-ONL-hard` (qa_hard): missing '5000 PLN'; does not cite LIM-PLA-ONL | answer: The daily cash deposit limit for the Platinum card is 20000 PLN. [LIM-PLA-CAS]
