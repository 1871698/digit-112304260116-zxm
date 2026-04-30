# 手写数字识别网页封装

这个目录把当前最优训练脚本 `train_digit_t4_maxscore.py` 的模型结构封装成了一个可网页调用的推理服务：

- 后端：`FastAPI`
- 前端：原生 `HTML + CSS + JavaScript`
- 推理：支持多 checkpoint 加权集成
- 输入模式：手写画板 + 图片上传
- 预处理：裁剪空白、缩放、居中、归一化
- 可选 TTA：默认开启，优先保精度

## 目录结构

```text
webapp/
  backend/
    app.py
    inference.py
    model.py
  frontend/
    index.html
    style.css
    app.js
  requirements.txt
```

## 你需要准备什么

1. 已经训练好的模型 checkpoint
2. checkpoint 默认放在项目根目录下的 `outputs_t4_maxscore/`

默认会自动扫描：

```text
outputs_t4_maxscore/maxscore_seed*_fold*.pt
```

也可以手动指定：

```powershell
$env:CHECKPOINT_PATHS="D:\path\fold1.pt,D:\path\fold2.pt"
```

## 安装依赖

建议在你训练模型所用的 Python 环境里安装：

```powershell
pip install -r D:\MachineLearning\digit-recognizer\webapp\requirements.txt
```

## 本地启动

在项目根目录执行：

```powershell
uvicorn webapp.backend.app:app --host 0.0.0.0 --port 8000
```

浏览器打开：

```text
http://127.0.0.1:8000
```

## 上传到实例中使用

如果你要上传到云实例或服务器，按这个顺序做最稳：

1. 把整个 `D:\MachineLearning\digit-recognizer\webapp` 目录上传到实例。
2. 把训练得到的 `.pt` checkpoint 一起上传到实例。
3. 在实例上保证目录结构类似：

```text
digit-recognizer/
  webapp/
  outputs_t4_maxscore/
```

4. 在实例里安装依赖：

```bash
pip install -r webapp/requirements.txt
```

5. 启动服务：

```bash
uvicorn webapp.backend.app:app --host 0.0.0.0 --port 8000
```

6. 如果实例开了安全组或防火墙，放行 `8000` 端口。
7. 浏览器访问：

```text
http://你的实例公网IP:8000
```

## 如果模型文件不在默认目录

你可以在实例里手动指定：

```bash
export CHECKPOINT_DIR=/path/to/checkpoints
uvicorn webapp.backend.app:app --host 0.0.0.0 --port 8000
```

或者：

```bash
export CHECKPOINT_PATHS=/path/a.pt,/path/b.pt,/path/c.pt
uvicorn webapp.backend.app:app --host 0.0.0.0 --port 8000
```

Windows PowerShell 写法：

```powershell
$env:CHECKPOINT_DIR="D:\MachineLearning\digit-recognizer\outputs_t4_maxscore"
uvicorn webapp.backend.app:app --host 0.0.0.0 --port 8000
```

## 建议

- 如果你追求最快响应，可以把 `ENABLE_TTA=false`
- 如果你追求最高精度，保留默认集成和 TTA
- 图片上传模式更适合手机拍照、截图和已有数字图片
- 手写画板模式更适合在线演示和交互测试
