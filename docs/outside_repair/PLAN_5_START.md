# Do Guangzhou models travel better when they start from chest X-rays?

Written on 31 December 2026, before `src/outside/start_test.py` was run. It follows [`PLAN_4_LIMIT.md`](PLAN_4_LIMIT.md),
which stays as it is. Later changes are listed at the end with their date and reason.

## What was already known when these rules were written

- The three `baseline` models, trained on Guangzhou X-rays from an ImageNet start, reach AUROC 0.997 on the Guangzhou
  test set and 0.646 on the 4,845 pool images from Vietnam (0.624, 0.676 and 0.639). With framing and brightness fixed
  they reach 0.706.
- Models trained on the Vietnam pool gained 0.041 from the chest X-ray start (0.832 against 0.792). They needed Vietnam
  labels. This test asks if the start also helps when the model sees **no** Vietnam image or label in training.

## The models

| Name | Start | Training images |
|---|---|---|
| `imagenet` | Everyday photographs (ImageNet) | Guangzhou |
| `chest` | `densenet121-res224-all`, the chest X-ray model of `PLAN_4_LIMIT.md` | Guangzhou |

- **Six models each**, in six pairs with the same seed: 42, 123, 2024, 1, 2 and 3. The three existing `baseline` models
  are the first three `imagenet` models, so nine models are trained. Six are used, not three, because the existing
  models already differ by 0.05 on the pool.
- Both starts use `src/train.py` with the unchanged `baseline` settings: same split, 224 x 224 pixels, up to 15 epochs,
  best epoch chosen on **Guangzhou** validation images. Nothing is chosen on Vietnam images.
- No Vietnam score is shown until all models are finished. The hold-out and the official test split are not used.
- By its published list, the chest X-ray model was trained on neither the Guangzhou nor the Vietnam X-rays.

## Main comparison

AUROC of `chest` minus `imagenet` on the **unchanged** pool images, mean of the six pairs. The 95% interval comes from
2,000 bootstrap draws of both the images (within each class) and the six pairs, so it includes the luck of training.

| Verdict | Rule |
|---|---|
| `better` | The interval is above zero and at least five of the six pairs improve |
| `better, but small` | As above, and the whole interval is below 0.02 |
| `no useful gain` | Not better, and the whole interval is below 0.02 |
| `unclear` | Anything else |

**Safety check at home.** The same difference on the Guangzhou test set. It passes if the whole 95% interval is above
-0.01. This set was used many times before, so it only guards against a loss.

**What follows.**

- `better` and the check passes: the starting point explains part of the drop, and the chest X-ray start is a candidate
  fix that needs no local labels. It would then need one confirmation at a new hospital.
- `better` and the check fails: a trade-off, not a fix.
- Otherwise: the gain of the limit test is not shown to carry over without local training images.

## Extra results

- The same comparison with framing and brightness fixed (99% interval). A lead only.
- The chest X-ray model **by itself**, using its own pneumonia output and no Guangzhou training, on the same images. This
  is a reference without a verdict. If it scores as high as the `chest` models, the credit belongs to its larger and more
  varied training data, not to the Guangzhou training.

## What this cannot show

- **Why the start helps.** The chest X-ray model saw more X-rays, from several hospitals, and some with pneumonia labels.
  These reasons are not separated.
- **A confirmed fix.** The pool has been used several times, so this is exploratory.
- **Anything about other chest X-ray models** or other hospitals.

The script can be stopped and restarted while it trains. It computes the results once, saves totals only and then refuses
to run again.

## Changes to this plan

None.
