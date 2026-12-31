# vLLMによるoffline推論
[ [**English**](./README_en.md) | 日本語 ]

[vLLM](https://github.com/vllm-project/vllm)を用いてプロンプトの推論結果を出力します。
推論実行前の準備や評価の実行方法については [推論および評価実行方法](../../README.md#推論および評価実行方法) を参照してください。

## インストール手順

uvによる典型的なインストール方法は次の通りです。

```bash
$ inference-modules/vllm
$ uv sync
```

vLLM と torch は CUDA 12.9 版を使うため、NVIDIA ドライバ 535 以降で動きます。
ドライバが 580 未満の環境では FlashInfer のサンプラーが動かないため、`VLLM_USE_FLASHINFER_SAMPLER=0` を設定して実行してください。

## configの編集

`config_sample.yaml`を編集して使用してください。

## chat template・reasoning・tool calling の設定

| 設定 | 内容 |
| --- | --- |
| `apply_chat_template` | `true` で tokenizer の chat template を使う。messages 入力のデータセット（JMultiWOZ-TC、BFCL など）では必須 |
| `tokenize_kwargs` | tokenizer に渡す追加引数。chat template を使うときは template 変数としても渡る（例: `enable_thinking`） |
| `model.reasoning_parser` | vLLM の reasoning parser 名（例: `qwen3`）。指定すると思考部分を `reasoning_content` に分けて保存する |
| `model.reasoning_parser_plugin` | 独自の reasoning parser を登録するモジュール名または Python ファイルのパス（例: `llm_jp_vllm.llmjp4`） |
| `reasoning_content_length` | reasoning 用に出力長とコンテキスト長へ足すトークン数 |
| `model.tool_call_parser` | vLLM の tool parser 名（例: `hermes`、`qwen3_coder`）。tools のあるデータセットでは必須で、生成文から `tool_calls` を読む |
| `model.tool_parser_plugin` | 独自の tool parser を登録するモジュール名または Python ファイルのパス。`tool_call_parser` でその登録名を指定する |

parser の設定は vLLM サーバの `--reasoning-parser` / `--reasoning-parser-plugin` / `--tool-call-parser` / `--tool-parser-plugin` に対応し、思考部分と tool call はサーバと同じ parser で取り出します。
reasoning parser と tool parser は別々に指定し、どちらもモデルの出力形式に合わせます。同じモデル系列でも世代によって tool call の形式が変わるため、reasoning parser から tool parser は決まりません。
tool parser が形式に合っていないとエラーにはならず、tool call を読めないまま評価されるため、モデルカードに書かれた parser を使ってください。

| モデル | `reasoning_parser` | `tool_call_parser` | 出典 |
| --- | --- | --- | --- |
| Qwen3 | `qwen3` | `hermes` | [Qwen のドキュメント](https://qwen.readthedocs.io/en/latest/framework/function_call.html#vllm) |
| Qwen3.5 | `qwen3` | `qwen3_coder` | [モデルカード](https://huggingface.co/Qwen/Qwen3.5-2B) |
| Gemma 4 | `gemma4` | `gemma4` | [vLLM の recipe](https://github.com/vllm-project/recipes/blob/main/Google/Gemma4.md) |
| LLM-jp-4 | `llmjp4` | `llmjp4` | [llm-jp-vllm](https://github.com/llm-jp/llm-jp-vllm) |

LLM-jp-4 の `llmjp4` parser は、依存に含まれる llm-jp-vllm を起動時に読み込んで登録するため、plugin を指定せずに名前だけで使えます。

```yaml
apply_chat_template: true
model:
  model: Qwen/Qwen3.5-2B
  reasoning_parser: qwen3
  tool_call_parser: qwen3_coder
```

### BFCL（Multi-Turn）

Multi-Turn のサンプルは、モデルの tool call を実行して結果を返しながら 1 ステップずつ生成します。各ステップは全サンプルの生成が終わるまで次へ進まないため、1 件の長い生成が全体を待たせます。
`reasoning_parser` を指定すると生成長の上限がなくなるので、`generation_config.max_tokens` か `reasoning_content_length` で上限を決めてください。

```yaml
generation_config:
  max_tokens: 4096
```

## 推論の実行

`config_sample.yaml`の設定にすべて従う場合はこちら。

```bash
$ uv run python inference.py inference --config config_sample.yaml
```

コマンドラインで各種設定をオーバーライドする場合はこちら。
（推論結果の保存先ディレクトリは `$OUTPUT_BASE_DIR/$RUN_NAME/` となる）

```bash
$ MODEL_NAME=llm-jp/llm-jp-3-13b
$ OUTPUT_BASE_DIR=./output
$ uv run python inference.py inference \
  --config ./config_sample.yaml \
  --model.model=$MODEL_NAME \
  --tokenizer.pretrained_model_name_or_path=$MODEL_NAME \
  --run_name="$RUN_NAME" \
  --output_base_dir="$OUTPUT_BASE_DIR" \
  --prompt_json_path=['../../../local_files/datasets/2.0.0/evaluation/path/to/prompts/*.eval-prompt.json']
```


主要パラメータを指定して簡易に推論を実行できる [eval.sh](./eval.sh) の使用例。

- 第1引数: MODEL_DIR
- 第2引数: TP
- 第3引数: MAX_SEQ_LEN
- 第4引数: PREFIX_CACHING (enable or disable)
- 第5引数以降: OPTIONS

```bash
$ CUDA_VISIBLE_DEVICES=0,1 ./eval.sh llm-jp/llm-jp-3-13b 2 2048 enable --run_name="13b-vllm-test1"
```
