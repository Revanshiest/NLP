# NLP — лабораторные работы

Репозиторий с лабораторными работами по NLP. Окружение — Python 3.10 в `../venv` (вне репозитория), PyTorch 2.5.1+cu124 (CUDA) подключён из глобального окружения.

## Лабораторная работа №1

Ноутбуки (выполнены, с выводами и графиками):

- [`lab1/01_pytorch_mlp.ipynb`](lab1/01_pytorch_mlp.ipynb) — полносвязные нейронные сети в PyTorch:
  - **R5 (вино, регрессия):** MLP `12 → 128 → 64 → 32 → 1`, тест: MSE 0.4427, RMSE 0.6654, MAE 0.5264, R² 0.4000 (baseline RMSE 0.8599);
  - **K8 (диабет, классификация, softmax):** MLP `16 → 128 → 64 → 32 → 3`, тест: Accuracy 0.8185, Macro-F1 0.4512, Weighted-F1 0.8180; сравнение схем взвешивания классов.
- [`lab1/02_word2vec.ipynb`](lab1/02_word2vec.ipynb) — собственная реализация Word2Vec (CBoW и SkipGram с negative sampling) на PyTorch, эмбеддинги слов и документов, PCA, сохранение в TSV и визуализация.

Результаты Word2Vec:

- `lab1/embeddings/` — векторные представления в TSV: полные (100D), PCA-50, PCA-3, метаданные, проекции документов (готово для TensorFlow Embedding Projector);
- `lab1/figures/` — локальные графики PCA-проекций и скриншоты из Projector;
- словарь: 5 254 леммы, размерность эмбеддингов 100; CBoW обучен 40 эпох, SkipGram — 15 эпох.

Данные: `data/R5clean.csv`, `data/K8clean.csv` (очищенные датасеты прошлого семестра), `data/Petitions.csv` (просьбы жильцов, 59 889 обращений).

Технические файлы: `tech/requirements.txt`, `tech/README.md`.

Запуск ноутбуков из корня репозитория:

```powershell
..\venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 lab1\01_pytorch_mlp.ipynb
..\venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 lab1\02_word2vec.ipynb
```
