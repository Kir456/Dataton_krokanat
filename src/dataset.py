import os
import random
from typing import Tuple, Union
import numpy as np
import pandas as pd
import torch
import torchaudio  

from torch.utils.data import Dataset

def load_audio(filepath: str, sample_rate: int) -> torch.Tensor:
    try:
        waveform, sr = torchaudio.load(filepath)
        
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
            
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            waveform = resampler(waveform)
            
        return waveform.squeeze(0)
        
    except Exception as e:
        return torch.zeros(sample_rate * 3, dtype=torch.float32)

def get_chunk(
    waveform: Union[torch.Tensor, np.ndarray],
    chunk_len: Union[Tuple[int, int], int],
    random_chunk: bool = True,
):
    ndim = len(waveform.shape)
    is_torch = False

    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().numpy()
        is_torch = True

    if ndim == 2:
        waveform = waveform[0]

    data_len = len(waveform)

    if isinstance(chunk_len, Tuple):
        chunk_len = int(np.random.uniform(*chunk_len))

    if data_len >= chunk_len:
        chunk_start = 0
        if random_chunk:
            chunk_start = random.randint(0, data_len - chunk_len)
        waveform = waveform[chunk_start : chunk_start + chunk_len]
    elif data_len > 0:
        repeat_factor = chunk_len // data_len + 1
        waveform = np.tile(waveform, repeat_factor)
        waveform = waveform[:chunk_len]
    else:
        print("Trying to pad an audio of zero length.")
        waveform = np.zeros(chunk_len, dtype=np.float32)

    if ndim == 2:
        waveform = waveform[None, :]
    if is_torch:
        waveform = torch.tensor(waveform)

    return waveform

# ==========================================
# 2. АУГМЕНТАЦИИ ДЛЯ ВОЛНЫ (НОВОЕ)
# ==========================================

def add_random_noise(waveform: torch.Tensor, noise_level: float = 0.005) -> torch.Tensor:
    """Добавляет легкий белый шум к аудио для повышения робастности модели"""
    noise = torch.randn_like(waveform) * noise_level
    return waveform + noise

# ==========================================
# 3. ОБНОВЛЕННЫЙ DATASET (ПОДДЕРЖКА КАРУСЕЛИ)
# ==========================================

class SpeakerDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        sample_rate: int,
        chunk_seconds: float,
        is_train: bool,
        base_dir: str | None = None,
        filepath_col: str = "filepath",
        speaker_id_col: str = "speaker_id",
    ):
        # 1. Читаем ВЕСЬ csv
        full_df = pd.read_csv(csv_path)
        self.file_col = filepath_col
        self.spk_col = speaker_id_col
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * float(chunk_seconds))
        self.is_train = is_train
        self.base_dir = base_dir

        assert self.file_col in full_df.columns, f"Column '{self.file_col}' not found"
        self.has_sid = self.spk_col in full_df.columns

        # 2. ГЛОБАЛЬНЫЙ СЛОВАРЬ (КРИТИЧЕСКИ ВАЖНО)
        # Мы формируем классы по ВСЕМУ датасету, а не только по текущему архиву
        if self.has_sid:
            speakers = sorted(full_df[self.spk_col].unique())
            self.speaker_to_label = {spk: i for i, spk in enumerate(speakers)}
        else:
            self.speaker_to_label = {}
        self.num_speakers = len(self.speaker_to_label)

        # 3. СУПЕР-БЫСТРАЯ ФИЛЬТРАЦИЯ (Без коллизий имен!)
        print(f"Индексация файлов в {self.base_dir}...")
        
        # Собираем уникальные "хвосты" путей с диска (например: "speaker_1/001.flac")
        valid_suffixes = set()
        for root, dirs, files in os.walk(self.base_dir):
            for f in files:
                # Соединяем путь и стандартизируем слеши
                full_path = os.path.join(root, f).replace('\\', '/')
                parts = full_path.split('/')
                # Берем последние 2 части: папку диктора и имя файла
                if len(parts) >= 2:
                    valid_suffixes.add(f"{parts[-2]}/{parts[-1]}")

        # Функция для проверки путей из CSV
        def check_path(csv_path):
            p = str(csv_path).replace('\\', '/')
            parts = p.split('/')
            if len(parts) >= 2:
                return f"{parts[-2]}/{parts[-1]}" in valid_suffixes
            return p in valid_suffixes
            
        # Фильтруем датафрейм
        exists_mask = full_df[self.file_col].apply(check_path)
        self.df = full_df[exists_mask].reset_index(drop=True)
        
        # Убираем временную колонку, если она осталась от старого кода
        if 'just_filename' in self.df.columns:
            self.df = self.df.drop(columns=['just_filename'])
            
        print(f"Готово! Найдено РЕАЛЬНЫХ файлов: {len(self.df)} (из {len(full_df)} общих)")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = row[self.file_col]
        
        if not os.path.isabs(path) and self.base_dir:
            path = os.path.normpath(os.path.join(self.base_dir, path))

        waveform = load_audio(path, self.sample_rate)
        waveform = get_chunk(waveform, self.num_samples, not self.is_train)
        
        # 4. ПРИМЕНЯЕМ АУГМЕНТАЦИЮ ТОЛЬКО ПРИ ОБУЧЕНИИ
        if self.is_train and random.random() < 0.3: # С вероятностью 30%
            waveform = add_random_noise(waveform)

        if self.has_sid:
            spk = row[self.spk_col]
            label = self.speaker_to_label[spk]
        else:
            label = -1
            
        return waveform, label