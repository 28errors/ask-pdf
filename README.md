# Ask This PDF

We stuffed a language model into a PDF. Open it in Chrome, type a question, press Enter. It quotes the answer from the document with its page number, shows two other possible answers, or says it can't find one. No server, no internet, no app.

![The demo page](docs/img/front-page.png)

![An answer](docs/img/answer-fifo-queue.png)

![A question the book does not cover](docs/img/refuses-off-topic.png)

## How it works

The PDF holds a search index of its own text and a 4.4 million parameter model (a fine-tuned `ms-marco-TinyBERT-L-2-v2`), stored as base64 in a hidden form field. A script finds the best passages, and the model picks the sentence that answers the question. The model runs in hand-written JavaScript (`web/ce.js`) inside Chrome's PDF viewer.

The demo PDF is in this repo: `Ask-This-PDF-Open-Data-Structures.pdf`. It is *Open Data Structures* by Pat Morin with a front page and the model added. Download it and open it in Chrome. The tool that builds these PDFs will be released separately.

## How well it works

On small tests I wrote myself, the top answer was right about 7 times in 10, and the right answer was in the top three about 8 times in 10. On the demo book it's lower: 43% and 52%. It sometimes answers questions the document doesn't cover. It quotes sentences and never summarises. Check the page it points to.

## Limits

- Chrome (probably Edge). Acrobat and Firefox are untested.
- About 3 seconds per answer.
- Adds about 4.5 MB to a PDF.

## Retraining

    pip install torch transformers pandas numpy
    python ce/train_ce.py --out runs/ce2 --data data_squad --epochs 4
    python ce/export_ce.py runs/ce2/best out/ce
    node eval/parity_ce.js out/ce.b64 out/ce.ref.json

You need SQuAD v2 in `data_squad/` first.

## Credits

- Base model `cross-encoder/ms-marco-TinyBERT-L-2-v2`, with `ms-marco-MiniLM-L-6-v2` as the teacher
- Fine-tuned on SQuAD v2 (CC BY-SA 4.0)
- Demo document: *Open Data Structures* by Pat Morin, CC BY 2.5 Canada, [opendatastructures.org](https://opendatastructures.org)
- Earlier project: [Paperweight](https://github.com/28errors/paperweight)
