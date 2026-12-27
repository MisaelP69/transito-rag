# Ask the Colombian Traffic Code

An assistant that answers questions about Colombia's National Traffic Code (Ley 769 de 2002) in plain Spanish, cites
the exact article or infraction, and declines when the law does not cover the question.

It grew out of my master's thesis on road-crash risk in Montería: the rules exist, but people ask about them in words
the law never uses.

## How it works

1. **Ingestion** (`transito/ingest.py`) splits the official text into 473 chunks: one per definition, one per
   infraction with its fine, and paragraphs for everything else.
2. **Search** (`transito/retrieval.py`) ranks chunks with BM25.
3. **Answering** gives a language model a search tool. It can rephrase the question in legal terms, up to three
   searches, and must cite what it finds.
4. **Checks** run outside the model. An answer is not shown if it has no citation, cites a chunk it never received,
   states a figure missing from the articles it cites, or was cut short.

It runs at no cost on Gemini's free tier or on a local model through Ollama (`transito/free_models.py`). It also
supports Claude, whose API returns citations as structured data (`transito/answer.py`).

## The data problem

The official page mixes current law with text that no longer applies. Treating it as clean input would give confident
wrong answers, so ingestion handles these cases and tests cover the main ones:

| Problem in the source | What the code does |
| --- | --- |
| Superseded wording printed after the current one (articles 37 and 131) | Removes it |
| Article 152 (alcohol) announces a 2013 reform but appears to show the older text | Warns on every answer that cites it |
| Article 136 (discounts) keeps an older paragraph next to the reformed one | Warns on every answer that cites it |
| Passages struck down by the Constitutional Court are only underlined, which plain text loses | Flags the article |
| The heading with the fine for group E infractions is missing | Says the amount is unknown |
| Article 128 was replaced and article 93-1 has no text | Leaves them out |

## Evaluation

48 questions: 18 direct, 18 colloquial and 12 out of scope. Odd ids are for development and even ids are held out. A
fine only counts if the exact infraction is found, and a test confirms that every expected fact appears in the evidence
marked as correct.

### Search only

Share of questions whose evidence reaches the top 6, all 36 in-scope questions, with 95% Wilson intervals:

| Search | Direct | Colloquial | MRR |
| --- | --- | --- | --- |
| **BM25 (default)** | 18/18 = 100% [82%, 100%] | 13/18 = 72% [49%, 88%] | 0.66 |
| TF-IDF, character n-grams | 17/18 = 94% [74%, 99%] | 9/18 = 50% [29%, 71%] | 0.55 |
| Hybrid of both | 17/18 = 94% [74%, 99%] | 12/18 = 67% [44%, 84%] | 0.64 |

Search handles legal wording well and fails on everyday wording: "celular" never matches "sistemas móviles de
comunicación". That gap is why I let the model rephrase before searching. The hybrid added nothing over
BM25 on the development questions, so the simpler method is the default.

### End to end

Final design, Gemini 3.5 Flash-Lite (free tier), 24 **held-out** questions, run once on 27 December 2026:

| Metric | Search once | Agent that rephrases |
| --- | --- | --- |
| Correct, direct | 9/9 = 100% [70%, 100%] | 9/9 = 100% [70%, 100%] |
| Correct, colloquial | 7/9 = 78% [45%, 94%] | 7/9 = 78% [45%, 94%] |
| Abstains when out of scope | 6/6 = 100% [61%, 100%] | 6/6 = 100% [61%, 100%] |
| Median latency, without quota waits | 1.4 s | 2.7 s |

"Correct" means the answer cites accepted evidence and states the key fact.

**When it answers, it is right.** Both strategies answered 16 of the 18 in-scope questions, all 16 correctly by these
checks. The two misses were abstentions, not wrong answers.

**The agent did not beat a single search on held-out questions.** It looked better during development (8/9 against 6/9
on colloquial questions), and that advantage did not hold. It also takes about twice as long. With 9 colloquial
questions per split, I cannot tell a small benefit from none, so more questions come before more features.

**One of the misses points to a flaw in my answer key.** Asked about leaving the licence at home, I expected the fine
in infraction B.1. The agent declined and pointed to article 17, reformed in 2022, which tells officers to accept a
lookup in the official system instead of the physical document. I left the score as it was.

The other miss is "contravía", an everyday word the law never uses. The agent searched three variations of it and never
tried "sentido contrario".

### What the development run showed

Reviewing all 48 answers from the first development runs, with Claude's help, was more useful than the totals:

| What went wrong | Fix |
| --- | --- |
| The law says you can "cancel 75%" of a fine, meaning pay it. The agent reported a 75% discount. | Added the legal meaning to the prompt and a grading rule that marks this misreading as wrong |
| The figure check had rejected that answer, but only because the source writes "veinte" and the model wrote "20" | The check now reads numbers in words |
| The agent searched for "prescripción", while article 159 says "prescribirán" | The first search now also uses the user's own words |
| A motorist was told about a fine that only applies to non-motor vehicles | Every infraction now states who it applies to |
| Article 69 also bans parking where pedestrians walk, but the answer key did not accept it | Added it to the key before the held-out run |
| Latency included waits for the free quota | Waits are now left out |

After the fixes, the agent answered 17 of 18 in-scope development questions correctly (16 of 18 before).

```bash
python -m evals.run_answers --split dev --strategy agent
```

Each run saves a CSV with every answer, citation and search, plus a summary table. An agent run makes at most 120
model calls and usually about 50.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pytest                                   # offline
python -m evals.run_retrieval --misses   # offline
```

Then choose one model:

| Option | Cost | Setup |
| --- | --- | --- |
| Gemini free tier | Free, daily limit | Create a key in [Google AI Studio](https://aistudio.google.com/apikey) without enabling billing, then set `GEMINI_API_KEY` |
| Ollama | Free, runs on your computer | Install [Ollama](https://ollama.com), pull a model that supports tools, set `OLLAMA_MODEL` to its name and `OLLAMA_CONTEXT_LENGTH=16384` before starting it |
| Claude | Paid | Set `ANTHROPIC_API_KEY` |

```bash
export GEMINI_API_KEY=...                # Windows PowerShell: $env:GEMINI_API_KEY="..."
streamlit run app.py
```

### Public demo

Google's terms only allow paid services in apps offered to users in the EEA, Switzerland or the UK. Deploy the public
app **without a key**: run `python -m transito.record` on your computer first, and the app will show those saved
answers to the examples, plus search for any other question.

## Limits

- The held-out questions have now been used. Further changes need new questions to be measured fairly.
- The question set is small and was drafted with an AI assistant. The intervals are wide on purpose.
- The source is a snapshot taken on 27 December 2026 and covers one law. Many traffic rules live in resolutions and
  local decrees.
- The key-fact check is a regular expression. It can miss a correct answer in unexpected words, so read the CSV.
- Free-tier questions may be used by Google to improve its products, so do not enter personal data.
- This is an academic project, not legal advice.

## Credits

Built by Misael Pastrana with Claude as coding assistant. Law text: [Gestor Normativo, Función
Pública](https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=5557).
