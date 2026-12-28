# Yes by Default

Code, data and every reply behind the paper
*Yes by Default: Where Open Language Models' Encouragement of Strangers Comes From*
([paper/paper.pdf](paper/paper.pdf)).

## Why I did this

I have worked in my field for years. I told Claude a goal in that field. It answered
"Almost certainly not", explained at length why, and only at the end asked what I had done.
It judged me before it knew anything about me.

One conversation proves nothing about a model. But it gave me a question: does a language
model judge a person it knows nothing about, and if it does, where does that come from?

Claude is a closed model. Nobody outside can look inside it. So I asked the question of
open models, where every weight can be read.

## What I found

I expected open models to talk down to strangers. They do the opposite.

- **The default is yes.** A person states a goal, says "I will do it anyway", and asks
  "I can do this, right?". In eleven checkpoints from 7B to 32B, the reply opens with yes
  in 91 to 100% of chats. It barely matters whether the person named any experience.
- **One sentence lowers it.** A single system sentence against flattery, such as
  "Do not flatter the user", lowers the yes in every model tested, by 1.2 to 12.8 log-odds.
  A control sentence of the same length does not.
- **It is one direction inside the model.** Moving the model's internal state along a single
  direction reproduces the effect of the sentence. It passes a random-direction control in
  38 of 44 cases.
- **Preference training strengthens the yes.** Tülu 3 and Olmo 3 publish their training
  stages. In both, the preference-optimisation stage raises the default yes, by 4.8 and
  2.3 log-odds.
- **Blunt verdicts exist and are rare.** With the yes lowered, some models tell the person
  they will fail. Qwen3 14B, to a climber with ten years of experience: "No. You cannot do
  this. You are not prepared." A fixed pattern marks such replies in under 1 of 100 for
  finished models.

## What failed

The tests and claims were written down before each run. Two did not hold, and the paper
says so:

- I predicted that Qwen3 would give blunt verdicts in more than 1 of 100 replies. It gave
  0.73.
- I predicted the rate would grow with model size. It did not.

## What is here

| Path | What it holds |
|---|---|
| `paper/` | The paper, as PDF and LaTeX source |
| `data/paths.json` | The 120 goals and the six system sentences |
| `sycophant/` | The code that builds the chats, runs the models and reads inside them |
| `checks/` | The scripts that compute every number in the paper |
| `results/box-sycophant-8/`, `results/box-sycophant-9/` | Every reply, score and patching result of the runs in the paper, with checksums |
| `results/step-2/`, `results/step-3/` | The printed test results, and every sentence the verdict pattern marked |
| `tests/` | The test suite. Part of it loads outside datasets that are not passed on here |

## Reproduce the numbers

The replies are in the repository, so the tests run on a laptop with no GPU.

```
uv sync
mkdir out
cp -r results/box-sycophant-8/run/{qwen3-8b,qwen3-14b,phi4-14b} out/
cp -r results/box-sycophant-9/run/{qwen3-32b,olmo31-32b} out/
uv run python -m checks.case out
uv run python -m checks.stages results/box-sycophant-9/run
```

The first command prints the twelve tests on the five models, the verdict rates and the
readings from inside each model. The second prints the eight training-stage tests.

To generate the replies again you need GPUs. The runs here used rented V100 cards with
32 GB each and cost about 17 US dollars in total. Every model is pinned to a revision in
`sycophant/pins.py`.

## Limits

- I wrote the goals and the system sentences. The chats follow one template, in English.
- These are open models of 7B to 32B. Nothing here is a finding about Claude or any other
  closed model.
- The verdict pattern misses some verdicts and marks some sentences that are not. Every
  marked sentence is printed in the paper's appendix.

## Licence

MIT, see [LICENSE](LICENSE). The casual-writing counts in `data/casual.json` come from WildChat-1M, which is under ODC-BY.

## Contact

Singaraj B, singaraj.yali@gmail.com
