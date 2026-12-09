"""人工生成的图文特征与柜数据（固定种子，逐值可复现）。

特征约定
========
* 图特征 16 维、文特征 16 维，FP64；每个柜的编码器输入维度固定。
* 已确认配对的双方共享一段 6 维“语义潜码”，再叠加独立噪声，使正例
  相似度可学、竞争候选可区分；未配对候选为独立抽样。
* 特征在登记阶段就固定落盘到内存对象，训练/质检/对照全程只读，
  保证“人工生成、可复核”。

柜清单（14 柜，每柜 ≤ 24 对，覆盖全部边界条件）
================================================
 c01..c10 常规柜（2..24 对，含未配对有效标本/说明作竞争候选）
 c11      仅 1 个有效配对 -> 不产生训练信号（合同硬规则）
 c12      含失效标本/失效说明，尾段缺一个有效说明仍可完成更新
 c13      同版本矛盾配对 -> 阻止该柜，其他柜不受连坐；次版本更正
 c14      交错切分时工作进程 1 全空 / 工作进程 0 首微段仅正例
 c_tie    两个说明特征完全相同 -> 质检同分按登记顺序
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IMG_DIM = 16
TXT_DIM = 16
LATENT_DIM = 6
MAX_PAIRS_PER_CABINET = 24


@dataclass(frozen=True)
class Specimen:
    """标本（图侧）登记项。``order`` 为柜内登记顺序。"""

    sid: str
    order: int
    feat: np.ndarray
    valid: bool = True
    note: str = ""


@dataclass(frozen=True)
class Description:
    """说明（文侧）登记项。"""

    did: str
    order: int
    feat: np.ndarray
    valid: bool = True
    note: str = ""


@dataclass(frozen=True)
class PairClaim:
    """一次配对上报（带版本号）；重复上报同版本只计一项贡献。"""

    sid: str
    did: str
    version: int
    submitter: str


@dataclass
class Cabinet:
    cid: str
    specimens: list[Specimen]
    descriptions: list[Description]
    claims: list[PairClaim] = field(default_factory=list)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _specimen(rng: np.random.Generator, sid: str, order: int,
              latent: np.ndarray | None, valid: bool = True,
              note: str = "") -> Specimen:
    noise = rng.normal(0.0, 0.35, size=IMG_DIM)
    feat = np.zeros(IMG_DIM, dtype=np.float64)
    if latent is not None:
        feat[:LATENT_DIM] = latent
    feat += noise
    if not valid:
        # 失效项保留可区分特征但不参与任何有效候选范围
        feat = feat * 0.0 + rng.normal(0.0, 5.0, size=IMG_DIM)
    return Specimen(sid=sid, order=order, feat=feat, valid=valid, note=note)


def _description(rng: np.random.Generator, did: str, order: int,
                 latent: np.ndarray | None, valid: bool = True,
                 note: str = "", clone_of: np.ndarray | None = None) -> Description:
    if clone_of is not None:
        # 同分校验柜：文特征位级相同，模型得分必然相同，落到登记序决胜
        feat = clone_of.copy()
    else:
        noise = rng.normal(0.0, 0.35, size=TXT_DIM)
        feat = np.zeros(TXT_DIM, dtype=np.float64)
        if latent is not None:
            feat[:LATENT_DIM] = latent
        feat += noise
        if not valid:
            feat = feat * 0.0 + rng.normal(0.0, 5.0, size=TXT_DIM)
    return Description(did=did, order=order, feat=feat, valid=valid, note=note)


def _regular_cabinet(cid: str, n_pairs: int, n_extra_img: int,
                     n_extra_txt: int, seed: int,
                     claims_version: int = 1,
                     invalid_tail: bool = False) -> Cabinet:
    """生成常规柜：n_pairs 个确认配对 + 各自的未配对有效竞争候选。"""
    rng = _rng(seed)
    specimens: list[Specimen] = []
    descriptions: list[Description] = []
    claims: list[PairClaim] = []

    for k in range(n_pairs):
        latent = rng.normal(0.0, 1.0, size=LATENT_DIM)
        specimens.append(_specimen(rng, f"{cid}-s{k:02d}", k, latent))
        d = _description(rng, f"{cid}-d{k:02d}", k, latent)
        descriptions.append(d)
        claims.append(PairClaim(f"{cid}-s{k:02d}", f"{cid}-d{k:02d}",
                                claims_version, "curator-a"))

    for e in range(n_extra_img):
        idx = n_pairs + e
        specimens.append(_specimen(rng, f"{cid}-sx{e:02d}", idx, None))
    for e in range(n_extra_txt):
        idx = n_pairs + e
        descriptions.append(_description(rng, f"{cid}-dx{e:02d}", idx, None))

    if invalid_tail:
        # 尾段少一个有效说明：最后一件标本的说明登记为失效，
        # 有效说明数比有效标本数少，流程不得卡住。
        bad_latent = rng.normal(0.0, 1.0, size=LATENT_DIM)
        specimens.append(_specimen(rng, f"{cid}-s-tail", n_pairs + n_extra_img,
                                   bad_latent, note="tail specimen, desc invalid"))
        descriptions.append(_description(
            rng, f"{cid}-d-tail", n_pairs + n_extra_txt, bad_latent,
            valid=False, note="withdrawn: missing effective description"))
    return Cabinet(cid=cid, specimens=specimens,
                   descriptions=descriptions, claims=claims)


def build_cabinets() -> list[Cabinet]:
    """构造全套 14 柜（确定性，种子与柜号绑定）。"""
    cabinets: list[Cabinet] = []

    # c01..c10：常规柜，配对数 2..24（含上限 24 的合同边界）
    pair_sizes = [2, 3, 4, 5, 8, 10, 12, 16, 20, 24]
    for k, n_pairs in enumerate(pair_sizes, start=1):
        cid = f"c{k:02d}"
        cabinets.append(_regular_cabinet(
            cid, n_pairs=n_pairs,
            n_extra_img=1 + (k % 3), n_extra_txt=1 + ((k + 1) % 3),
            seed=1000 + k))

    # c11：只有一对有效配对 -> 无训练信号（另放两件失效项验证仍被剔除）
    c11 = _regular_cabinet("c11", n_pairs=1, n_extra_img=1, n_extra_txt=1,
                           seed=1011)
    c11.specimens.append(_specimen(_rng(901), "c11-bad-s", len(c11.specimens),
                                   None, valid=False, note="damaged specimen"))
    c11.descriptions.append(_description(_rng(902), "c11-bad-d",
                                         len(c11.descriptions), None,
                                         valid=False, note="illegible label"))
    cabinets.append(c11)

    # c12：尾段缺一个有效说明
    cabinets.append(_regular_cabinet(
        "c12", n_pairs=6, n_extra_img=2, n_extra_txt=1,
        seed=1012, invalid_tail=True))

    # c13：同版本矛盾配对（同标本被配给两个说明），次版本更正
    c13 = _regular_cabinet("c13", n_pairs=5, n_extra_img=1, n_extra_txt=2,
                           seed=1013)
    s0, d1 = "c13-s00", "c13-d01"
    c13.claims.append(PairClaim(s0, d1, version=1, submitter="curator-b"))
    # 重复上报同版本同配对：去重后只产生一项贡献
    c13.claims.append(PairClaim("c13-s01", "c13-d01", version=1,
                                submitter="curator-a"))
    c13.claims.append(PairClaim("c13-s01", "c13-d01", version=1,
                                submitter="curator-a-dup"))
    cabinets.append(c13)

    # c14：交错切分时工作进程 1 全空（偶数登记序全为未配对候选），
    # 且工作进程 0 的第一个微段只有正例（候选分母仍是整柜）
    rng = _rng(1014)
    c14 = Cabinet(cid="c14", specimens=[], descriptions=[], claims=[])
    # 4 个配对，全部放在偶数登记序；奇数序放未配对有效候选
    pair_latents = [rng.normal(0.0, 1.0, size=LATENT_DIM) for _ in range(4)]
    s_order, d_order = 0, 0
    for k, latent in enumerate(pair_latents):
        c14.specimens.append(_specimen(rng, f"c14-s{k:02d}", s_order, latent))
        s_order += 2
        c14.descriptions.append(_description(rng, f"c14-d{k:02d}", d_order,
                                             latent))
        d_order += 2
        c14.claims.append(PairClaim(f"c14-s{k:02d}", f"c14-d{k:02d}",
                                    1, "curator-a"))
    for e in range(4):
        c14.specimens.append(_specimen(rng, f"c14-sx{e:02d}", 2 * e + 1, None))
        c14.descriptions.append(_description(
            rng, f"c14-dx{e:02d}", 2 * e + 1, None))
    c14.specimens.sort(key=lambda s: s.order)
    c14.descriptions.sort(key=lambda d: d.order)
    cabinets.append(c14)

    # c_tie：全部说明特征完全相同 -> 任意标本对所有说明得分相同，
    # 排名完全由登记顺序（稳定排序）决定，直接验证同分决胜规则。
    rng = _rng(1015)
    c_tie = Cabinet(cid="c_tie", specimens=[], descriptions=[], claims=[])
    latent = rng.normal(0.0, 1.0, size=LATENT_DIM)
    c_tie.specimens.append(_specimen(rng, "c_tie-s0", 0, latent))
    c_tie.specimens.append(_specimen(rng, "c_tie-s1", 1, None))
    d0 = _description(rng, "c_tie-d0", 0, latent)
    c_tie.descriptions.append(d0)
    for order in (1, 2, 3):
        c_tie.descriptions.append(_description(
            rng, f"c_tie-d{order}", order, None, clone_of=d0.feat,
            note="identical feature -> score tie resolved by registration order"))
    c_tie.claims.append(PairClaim("c_tie-s0", "c_tie-d0", 1, "curator-a"))
    cabinets.append(c_tie)

    return cabinets


def correction_claims_for_c13() -> list[PairClaim]:
    """c13 复核后的更正版本（v2）：撤回矛盾，只保留合法配对。"""
    return [PairClaim(f"c13-s{k:02d}", f"c13-d{k:02d}", 2, "curator-review")
            for k in range(5)]
