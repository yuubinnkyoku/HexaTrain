# loss-1c capture-6 Phase B 結果 (BLOCKED、device なし、build pair 消費済み)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-capture6-20270102` の capture-6 登録
`d3ac6fdbe5f8602086cfd7d588ce988e50513219` (親 `ed0c5f1`)。独立 Phase B の静的レビューで
**BLOCKED**。capture-6 の登録・runner・evidence・build pair は保存し置換しない。device 実行・
ADB・gate は行っていない (build pair 1 回は消費済み)。

phase_b=BLOCKED

## 指摘 (capture-7 で修正)

1. **native header L223 `hasSymlinkComponent(dest)` / L376 `hasSymlinkComponent(dest_)`** が
   まだ全 ancestor を走査しており、anchor 設計 (anchor より上は alias 許容) と矛盾する。
   init と publication の両方で anchor より下の component のみを検査する共有 device 検査に
   する必要がある。
2. **Kotlin の alias 検証**が 2 つの canonicalize 済み child を比較しているため、app 内の
   symlink があっても両者が同じ symlink 先に解決し一致しうる。mkdir 前に
   `canonical child == File(canonicalAnchor, "no_backup/loss1c").absolutePath` を比較し、先に
   exact approved anchor を検証する必要がある。
3. **共有 below-trusted-anchor device 検査**を init と publication (commit) の両方で実装する:
   device mode と固定 approved anchor を保持し、`no_backup` / root / leaf / staging を再検査、
   予期しない filesystem error を拒否し、ENOENT は適切な箇所のみ許容する。host は従来の
   full ancestry を維持する。弱化しない。
4. **実 filesystem 回帰テスト**を追加する: platform alias (trusted anchor より上) は受理され、
   child symlink (dangling/stale 含む) は init と publication の両方で production shared helper
   により拒否されること (private temporary tree、必要なら WSL POSIX)。lexical test のみでは
   不十分。
5. 数値コード不変の確認。runner 安全条件、fresh paths/hashes、APK pair 1 回 build (offline
   tests の後)、audits、Fast/Host チェック。

## 予算

capture-6 は build pair 1 回を消費済みで device 未実行。capture-7 は新規の 1 build pair 予算。
