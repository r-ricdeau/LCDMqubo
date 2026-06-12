# RLQUBO

RLQUBO は，QUBO（Quadratic Unconstrained Binary Optimization）問題を GPU 上で解くための実験用コードです。  
本リポジトリには複数の実装候補が含まれていますが，現在の本体は `parallel_chaos2/` です。

`parallel_chaos2` は，カオス時系列データを用いて各ビットの更新方向を決定し，その後に局所探索で QUBO のエネルギーを改善する CUDA 実装です。複数のブロックが独立した解候補を並列に保持し，適応的なしきい値更新により，より良い解へ誘導する構成になっています。

## ディレクトリ構成

```text
.
├── README.md              # 本ファイル
├── parallel_chaos2/       # 現在の本体実装
│   ├── host.cu            # ホスト側処理，入出力，GPU メモリ管理，実行ループ
│   ├── qubosolver.cu      # CUDA カーネル本体
│   ├── header.h           # 問題サイズ・GPU・探索パラメータ
│   ├── Makefile           # ビルド用 Makefile
│   └── run.sh            # 実行例
├── parallel_chaos/        # 旧版または関連実装
├── chaos/                 # カオス時系列データおよび関連コード
├── arbitrary_acf/         # 自己相関を変えた時系列データ群
├── MCTS/                  # MCTS 系の実験実装
├── qubo_instance/         # 問題インスタンス
└── q-base/                # ベースライン実装
```

## 必要環境

- NVIDIA GPU
- CUDA Toolkit（`nvcc` が利用できること）
- GNU Make
- C/C++ コンパイラ

本コードは CUDA を直接用いる研究用プロトタイプです。問題サイズや GPU 構成は実行時引数ではなく，主に `parallel_chaos2/header.h` のマクロで指定します。

## ビルド方法

```bash
cd parallel_chaos2
make
```

ビルドに成功すると，実行ファイル `parachaos` が生成されます。

Makefile では次のように `nvcc` を用いています。

```bash
nvcc --ptxas-options=-v --expt-relaxed-constexpr -O3 host.cu -o parachaos
```

## 実行方法

`parachaos` は 3 つの引数を取ります。

```bash
./parachaos <QUBOファイル> <カオス時系列CSV> <lag>
```

例：

```bash
./parachaos ../qubo_instance/Gset/G1 ../chaos/ft_surrogate.csv 1
```

引数の意味は次の通りです。

| 引数 | 意味 |
|---|---|
| `<QUBOファイル>` | QUBO 行列を記述した入力ファイル |
| `<カオス時系列CSV>` | カオス時系列データ．1 行に 1 つの整数値を置く形式 |
| `<lag>` | カオス時系列を読む間隔．`run.sh` では 1 から 10 までを試す |

現在の `host.cu` では，QUBO ファイルの 1 行目を読み飛ばし，それ以降を空白区切りの数値列として読み込みます。対角成分は線形項として扱われ，非対角成分は二次項として扱われます。

## 実行例：`run.sh`

`parallel_chaos2/run.sh` には実行例があります。

```bash
#/bin/sh
list=("1" "2" "3" "4" "5" "6" "7" "8" "9" "10")
data=08BIT
for LAG in ${list[@]}
do
    ./parachaos ../qubo_instance/Gset/G1 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G1
    ./parachaos ../qubo_instance/Gset/G6 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G6
    ./parachaos ../qubo_instance/Gset/G11 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G11
    ./parachaos ../qubo_instance/Gset/G14 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G14
    ./parachaos ../qubo_instance/Gset/G18 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G18
done
# grep "Best" log
```

このスクリプトは，次の条件を仮定しています。

- `parachaos` が `parallel_chaos2/` 内にビルド済みである
- 入力問題が `../qubo_instance/Gset/` 以下に置かれている
- カオス時系列データ `../chaos/08BIT.csv` が存在する
- 出力先ディレクトリ `log/` が存在する

実行前に，必要に応じてログディレクトリを作成してください。

```bash
cd parallel_chaos2
mkdir -p log
chmod +x run.sh
./run.sh
```

特定の結果だけ確認したい場合は，例えば次のようにします。

```bash
grep "Best" log/*
grep "Worst energy" log/*
grep "Average energy" log/*
grep "time =" log/*
```

## 主なパラメータ

`parallel_chaos2/header.h` で主要なパラメータを指定します。

| パラメータ | 現在値 | 意味 |
|---|---:|---|
| `N` | `1024` | GPU 内部で扱うビット数．2 の冪である必要があります |
| `M` | `800` | 実際に評価する問題サイズ |
| `BIT_PER_THREAD` | `4` | 1 スレッドが保持するビット数 |
| `N_THREADS` | `N / BIT_PER_THREAD` | 1 ブロックあたりのスレッド数 |
| `N_BLOCKS` | `142` | 並列に走らせる解候補数．現在は RTX 6000 Ada 向け設定 |
| `QUEUE_SIZE` | `N_BLOCKS` | 保持する解候補数 |
| `NGPUS` | `1` | 使用 GPU 数 |
| `GPU_ID` | `0` | 1 GPU 実行時に使う GPU 番号 |
| `STEP` | `M` | 探索ステップ数 |
| `CHAOS_SIZE` | `10000000` | 読み込むカオス時系列の最大長 |
| `FORGET_RATE` | `0.99` | しきい値更新時の忘却率 |
| `REDUCTION_RATE` | `0.999` | ground truth energy 更新時の緩和率 |
| `TH_DELTA` | `1` | しきい値更新幅 |
| `BIT_PER_LCDM` | `1` | LCDM あたりのビット数 |

問題サイズや GPU を変更した場合は，`header.h` を編集してから再ビルドしてください。

```bash
make clean  # Makefile に clean がない場合は rm -f parachaos
make
```

現在の Makefile には `clean` ターゲットがないため，実際には次のように削除してから再ビルドします。

```bash
rm -f parachaos
make
```

## 出力内容

実行すると，おおむね次の情報が標準出力に表示されます。

- `lag`
- 入力ファイル名
- `N`, `BIT_PER_THREAD`, `N_BLOCKS`, `QUEUE_SIZE`, `STEP`
- GPU の compute capability
- 各ブロックのエネルギーと検算値
- 最良解 `Best`
- `Worst energy`
- `Average energy`
- 実行時間 `time`
- フリップ数 `flips`
- `flips/s`
- `eval/s`
- occupancy 情報
- `Best of best`
- CDR（Chaos Decision Rate）関連の統計

また，探索中のベストエネルギー列が `plot.py` にカンマ区切りで出力されます。必要に応じて，Python スクリプトとして整形して可視化してください。

## アルゴリズム概要

`parallel_chaos2` では，CUDA の 1 ブロックが 1 つの解候補を担当します。各スレッドは `BIT_PER_THREAD` 個のビットを保持し，合計で `N` ビットの候補解を表現します。実際の評価対象は先頭 `M` ビットです。

各ステップでは，まずカオス時系列と各ビットのしきい値 `d_btth` を比較し，ビットごとの更新方向を決定します。その方向に従って改善可能なビットを反転し，その後，通常の局所探索により局所最適解まで移動します。

得られた解が改善していれば，その解を各ブロックの best solution として保存します。さらに，改善履歴をもとに各ビットのしきい値を更新し，次のステップでのカオス決定を調整します。

大まかな流れは次の通りです。

1. QUBO 行列とカオス時系列を読み込む
2. GPU 上に複数の解候補を初期化する
3. カオス時系列としきい値から，各ビットの更新方向を決める
4. 指定された方向に沿って改善フリップを行う
5. 局所探索で局所最適解まで移動する
6. 改善があれば best solution を更新する
7. 改善履歴に基づいてしきい値を更新する
8. `STEP` 回繰り返す
9. 最良解，平均性能，スループット，CDR などを出力する

## 注意点

- 本コードは研究用プロトタイプであり，汎用 QUBO ソルバとして整理されたものではありません。
- 問題サイズ `N`, `M` はコンパイル時に固定されています。
- `N` は 2 の冪である必要があります。
- `M` は `N` 以下である必要があります。
- `run.sh` は `log/` ディレクトリを自動作成しないため，事前に `mkdir -p log` が必要です。
- GPU を変更する場合は，`N_BLOCKS` や `GPU_ID` を環境に合わせて調整してください。
- カオス時系列ファイルは `CHAOS_SIZE` 以内で読み込まれますが，選択した `lag`, `STEP`, `N_BLOCKS`, `M` に対して十分な長さが必要です。

## トラブルシューティング

### `Usage: ./parachaos txtfile chaos_data inter_decision_lag` と表示される

引数が不足しています。次の形式で実行してください。

```bash
./parachaos <QUBOファイル> <カオス時系列CSV> <lag>
```

### `Error: M should not be greater than N.` と表示される

`header.h` で `M` が `N` より大きく設定されています。`M <= N` となるように修正してください。

### `Error: N should be 2^k.` と表示される

`N` は 2 の冪である必要があります。例：`1024`, `2048`, `4096` など。

### `./log/...: No such file or directory` となる

`run.sh` の出力先である `log/` が存在しません。次を実行してください。

```bash
mkdir -p log
```

### CUDA 関連のエラーが出る

CUDA Toolkit, GPU ドライバ，GPU 番号 `GPU_ID`，および `N_BLOCKS` の設定を確認してください。`header.h` では現在，RTX 6000 Ada 向けに `N_BLOCKS = 142` が選択されています。

## 最小実行手順

```bash
cd parallel_chaos2
make
mkdir -p log
./parachaos ../qubo_instance/Gset/G1 ../chaos/ft_surrogate.csv 1
```

複数の lag と Gset インスタンスをまとめて試す場合：

```bash
cd parallel_chaos2
make
mkdir -p log
chmod +x run.sh
./run.sh
```
