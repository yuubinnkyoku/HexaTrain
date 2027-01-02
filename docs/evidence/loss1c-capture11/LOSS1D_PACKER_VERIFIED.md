# loss-1d packer 独立検証 (Astra、262087c)

2027-01-02 JST。独立検証者 (Astra) が `262087cb92d2e00ecb168cbfc3a2faa0a179479c` を検証。

- origin 一致。
- 12 ケースの raw hi+lo バイトが c11 と momentum から再生成したものと一致。
- aggregate digest
  `40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b` を確認。

loss-1d の次工程: offline simulator のみ (device/build/prereg なし)。
