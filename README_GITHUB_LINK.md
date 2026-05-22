# GitHub 关联说明（本地已初始化后可直接执行）

本目录用于 GitHub 版本管理：
- 包含核心源码与说明文档
- 已通过 `.gitignore` 排除大文件（模型、npy、输出结果等）

## 1) 初始化仓库（如果还没初始化）
```bash
git init
git add .
git commit -m "init: final paper source package"
```

## 2) 关联你的 GitHub 仓库
把下面 URL 替换成你的仓库地址：
```bash
git remote add origin https://github.com/<your-username>/<your-repo>.git
```

如果已存在 origin：
```bash
git remote set-url origin https://github.com/<your-username>/<your-repo>.git
```

## 3) 推送到 GitHub
```bash
git branch -M main
git push -u origin main
```

## 4) 常见问题
- 如果提示大文件超限（>100MB），请确认这些文件被 `.gitignore` 排除。
- 如果之前已经 `git add` 过大文件，可执行：
```bash
git rm -r --cached .
git add .
git commit -m "chore: re-index with gitignore"
```
