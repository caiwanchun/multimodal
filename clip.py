import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        # raise NotImplementedError("TODO-08 Step 2")
        scores = images @ transposed
        return scores

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        # images: [B,512]
        # texts:  [B,512]
        # similarity 返回 [B,B]，第 i 行第 j 列是图像 i 与文本 j 的相似度。
        # 正确配对位于对角线 (i,i)。
        # raise NotImplementedError("TODO-09 Step 1")
        scores = self.similarity(images,texts)

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        # raise NotImplementedError("TODO-09 Step 3")
        # 余弦相似度乘以温度缩放因子，得到用于 softmax 的 logits。
        # 形状保持 [B,B]。
        logits = scores * scale

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        losses = []
        for direction in (logits, logits.T):
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            # 对每个候选列做 exp，然后沿候选轴 axis=1 求和。
            # sums 形状 [B]，每个元素是该行所有候选 exp(shifted) 的和。
            # raise NotImplementedError("TODO-09 Step 6")
            exponentials = np.exp(shifted)
            sums = exponentials.sum(axis=1)

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            # 对每一行 i，正确候选是列 i，因此使用 shifted[i,i]。
            # raise NotImplementedError("TODO-09 Step 7")
            row_losses = []
            for i in range(shifted.shape[0]):
                row_losses.append(math.log(float(sums[i]))-float(shifted[i,i]))

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            # 该方向的平均交叉熵损失 = 所有行损失之和 / 行数 B。
            # raise NotImplementedError("TODO-09 Step 8")
            direction_loss = sum(row_losses)/len(row_losses)
            losses.append(direction_loss)

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        # losses 中依次是 image->text 和 text->image 两个方向的平均损失。
        # 对二者再取平均，并转成 Python float 标量返回。
        # raise NotImplementedError("TODO-09 Step 9")
        return float(sum(losses)/len(losses))

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
