# -*- coding: utf-8 -*-

"""
Упрощенный прототип детекции событий для одного столика на видео.

Скрипт:
1) Загружает видео.
2) Загружает или предлагает выбрать ROI столика.
3) Детектирует людей (YOLOv8n) и проверяет пересечение с ROI столика.
4) Ведет машину состояний: empty/occupied.
5) Логирует события и считает среднюю задержку между уходом и следующим подходом.
6) Сохраняет визуализированное видео, CSV событий и текстовый отчет.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

# Тип для прямоугольника: (x, y, width, height)
Rect = Tuple[int, int, int, int]


def parse_args() -> argparse.Namespace:
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(description="Table event detection prototype")

    # Путь к входному видео (обязательный аргумент)
    parser.add_argument("--video", required=True, help="Path to input video")

    # Пути выходных артефактов
    parser.add_argument("--output", default="output.mp4", help="Path to output video")
    parser.add_argument("--events", default="events.csv", help="Path to events CSV")
    parser.add_argument("--report", default="report.txt", help="Path to text report")

    # Путь к файлу с ROI столика
    parser.add_argument("--roi-file", default="roi.json", help="Path to saved ROI JSON")

    # Если флаг указан, ROI выбирается заново, даже если roi.json уже существует
    parser.add_argument(
        "--force-roi",
        action="store_true",
        help="Force manual ROI selection even if roi file exists",
    )

    # Модель YOLO (локальный файл или имя модели)
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model path or name (default: yolov8n.pt)",
    )

    # Порог уверенности для детекции людей
    parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.35,
        help="Confidence threshold for person detections",
    )

    # Количество подряд кадров для подтверждения смены состояния
    parser.add_argument(
        "--stable-frames",
        type=int,
        default=8,
        help="Consecutive frames required to confirm state change",
    )

    # Показывать ли окно обработки в реальном времени
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show live preview window while processing",
    )

    # Ускорение: запускать детекцию не на каждом кадре, а раз в N кадров
    parser.add_argument(
        "--lowerfreq",
        type=int,
        default=1,
        help="Run person detection every N frames (default: 1 = every frame)",
    )

    # Ускорение: уменьшать кадр для детекции до P% от исходного размера
    parser.add_argument(
        "--lowerres",
        type=int,
        default=100,
        help="Downscale frame for detection in percent (1..100, default: 100)",
    )

    # Использовать CUDA (если доступна). Поддержаны оба варианта написания флага.
    parser.add_argument(
        "--cuda",
        "--CUDA",
        action="store_true",
        dest="cuda",
        help="Use CUDA for YOLO inference if available",
    )

    # Печатать прогресс каждые N кадров
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N frames (0 disables)",
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Валидация пользовательских параметров."""
    if args.lowerfreq < 1:
        raise ValueError("--lowerfreq must be >= 1")
    if args.lowerres < 1 or args.lowerres > 100:
        raise ValueError("--lowerres must be in range 1..100")
    if args.stable_frames < 1:
        raise ValueError("--stable-frames must be >= 1")


def resolve_device(use_cuda: bool) -> str:
    """Выбор устройства инференса: CPU или CUDA."""
    if not use_cuda:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda:0"

    print("CUDA requested but not available, falling back to CPU.")
    return "cpu"


def rect_intersection_area(a: Rect, b: Rect) -> int:
    """Площадь пересечения двух прямоугольников в формате (x, y, w, h)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    if x2 <= x1 or y2 <= y1:
        return 0

    return (x2 - x1) * (y2 - y1)


def load_or_select_roi(video_path: str, roi_file: str, force_roi: bool = False) -> Rect:
    """
    Загружает ROI столика из JSON.
    Если файла нет (или указан --force-roi), просит выбрать ROI вручную на первом кадре.
    """
    roi_path = Path(roi_file)

    # Используем сохраненный ROI, если он есть и не запрошен принудительный перевыбор.
    if roi_path.exists() and not force_roi:
        with roi_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        roi = tuple(data["roi"])
        if len(roi) == 4:
            print(f"Using saved ROI from {roi_file}: {roi}")
            return int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])

    # Читаем первый кадр для ручного выбора ROI.
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()

    if not ok:
        raise RuntimeError("Failed to read first frame for ROI selection")

    # Создаем окно ограниченного размера для удобного выбора ROI.
    roi_window = "Select table ROI and press ENTER"
    cv2.namedWindow(roi_window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(roi_window, 1080, 720)

    print("ROI selection window opened (1080x720). Select table area and press ENTER.")
    selected = cv2.selectROI(roi_window, frame, False, False)
    cv2.destroyWindow(roi_window)

    x, y, w, h = map(int, selected)
    if w <= 0 or h <= 0:
        raise RuntimeError("ROI selection cancelled or invalid")

    # Сохраняем ROI в JSON для следующих запусков.
    with roi_path.open("w", encoding="utf-8") as f:
        json.dump({"roi": [x, y, w, h]}, f, ensure_ascii=False, indent=2)

    print(f"Saved ROI to {roi_file}: {(x, y, w, h)}")
    return x, y, w, h


def detect_people_in_roi(
    model: YOLO,
    frame: np.ndarray,
    table_roi: Rect,
    conf_thres: float,
    lowerres_percent: int,
    device: str,
) -> Tuple[bool, List[Rect]]:
    """
    Детектирует людей на кадре и возвращает:
    1) есть ли хотя бы один человек в ROI столика,
    2) список person bbox, пересекающих ROI столика.

    Для ускорения возможно уменьшение кадра до lowerres_percent.
    """
    # При необходимости уменьшаем кадр для инференса.
    if lowerres_percent < 100:
        scale = lowerres_percent / 100.0
        infer_frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        roi_for_infer = (
            int(table_roi[0] * scale),
            int(table_roi[1] * scale),
            max(1, int(table_roi[2] * scale)),
            max(1, int(table_roi[3] * scale)),
        )
    else:
        scale = 1.0
        infer_frame = frame
        roi_for_infer = table_roi

    # Инференс YOLO.
    results = model.predict(source=infer_frame, conf=conf_thres, verbose=False, device=device)

    boxes_in_roi: List[Rect] = []

    for result in results:
        if result.boxes is None:
            continue

        xyxy = result.boxes.xyxy.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)

        for box, class_id in zip(xyxy, cls):
            # В COCO класс 0 = person.
            if class_id != 0:
                continue

            x1, y1, x2, y2 = map(int, box)
            person_rect = (x1, y1, max(0, x2 - x1), max(0, y2 - y1))

            # Оставляем только людей, которые пересекаются с ROI столика.
            if rect_intersection_area(roi_for_infer, person_rect) <= 0:
                continue

            # Если инференс был на уменьшенном кадре, масштабируем bbox обратно.
            if scale != 1.0:
                ox1 = int(x1 / scale)
                oy1 = int(y1 / scale)
                ow = int(person_rect[2] / scale)
                oh = int(person_rect[3] / scale)
                boxes_in_roi.append((ox1, oy1, max(0, ow), max(0, oh)))
            else:
                boxes_in_roi.append(person_rect)

    return len(boxes_in_roi) > 0, boxes_in_roi


def update_state_machine(
    occupied_now: bool,
    t_sec: float,
    stable_frames: int,
    current_state: str,
    candidate_state: str,
    candidate_count: int,
    last_empty_time: Optional[float],
) -> Tuple[str, str, int, Optional[float], List[Dict[str, float]]]:
    """
    Обновляет состояние столика с гистерезисом (stable_frames).
    Возвращает обновленные значения и список новых событий.
    """
    events: List[Dict[str, float]] = []
    instant_state = "occupied" if occupied_now else "empty"

    # Если мгновенное состояние совпадает с подтвержденным, ничего не меняем.
    if instant_state == current_state:
        return current_state, current_state, 0, last_empty_time, events

    # Иначе копим подтверждение смены состояния.
    if instant_state != candidate_state:
        candidate_state = instant_state
        candidate_count = 1
    else:
        candidate_count += 1

    # Пока не набрали stable_frames - переход не фиксируем.
    if candidate_count < stable_frames:
        return current_state, candidate_state, candidate_count, last_empty_time, events

    # Подтвержденная смена состояния.
    prev_state = current_state
    current_state = candidate_state
    candidate_count = 0

    # occupied -> empty
    if prev_state == "occupied" and current_state == "empty":
        events.append({"time_sec": t_sec, "event": "table_became_empty"})
        last_empty_time = t_sec

    # empty -> occupied
    elif prev_state == "empty" and current_state == "occupied":
        events.append({"time_sec": t_sec, "event": "table_became_occupied"})

        # Если ранее было событие empty, фиксируем подход и задержку.
        if last_empty_time is not None:
            events.append(
                {
                    "time_sec": t_sec,
                    "event": "approach_after_empty",
                    "delay_sec": t_sec - last_empty_time,
                }
            )
            last_empty_time = None

    return current_state, candidate_state, candidate_count, last_empty_time, events


def draw_overlay(frame: np.ndarray, table_roi: Rect, current_state: str, person_boxes: List[Rect]) -> None:
    """Рисует ROI столика и bbox людей, которые пересекают ROI."""
    tx, ty, tw, th = table_roi

    # Цвет ROI столика зависит от текущего состояния.
    if current_state == "occupied":
        color = (0, 0, 255)  # красный
        label = "occupied"
    else:
        color = (0, 255, 0)  # зеленый
        label = "empty"

    cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), color, 2)
    cv2.putText(
        frame,
        f"Table: {label}",
        (tx, max(20, ty - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )

    # Рисуем bbox людей, которые были засчитаны как находящиеся в зоне столика.
    for (x, y, w, h) in person_boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)


def build_events_dataframe(events: List[Dict[str, float]]) -> pd.DataFrame:
    """Преобразует список событий в DataFrame с обязательными колонками."""
    events_df = pd.DataFrame(events)

    if events_df.empty:
        events_df = pd.DataFrame(columns=["time_sec", "event", "delay_sec"])

    if "delay_sec" not in events_df.columns:
        events_df["delay_sec"] = np.nan

    return events_df


def compute_mean_delay(events_df: pd.DataFrame) -> Optional[float]:
    """Считает среднюю задержку по событиям approach_after_empty."""
    delay_values = (
        events_df.loc[events_df["event"] == "approach_after_empty", "delay_sec"]
        .dropna()
        .astype(float)
        .tolist()
    )

    if not delay_values:
        return None

    return float(np.mean(delay_values))


def write_report(report_path: str, mean_delay: Optional[float], sample_count: int) -> None:
    """Записывает текстовый отчет в файл."""
    lines = [
        "Table event detection report",
        f"Number of delay samples: {sample_count}",
        "Mean delay: N/A (not enough events)"
        if mean_delay is None
        else f"Mean delay: {mean_delay:.2f} sec",
    ]

    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Главная функция: полный пайплайн обработки видео."""
    args = parse_args()
    validate_args(args)

    # Загружаем ROI столика (или выбираем вручную).
    table_roi = load_or_select_roi(args.video, args.roi_file, force_roi=args.force_roi)

    # Выбираем устройство инференса.
    device = resolve_device(args.cuda)

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    print(
        f"Inference settings: device={device}, lowerfreq={args.lowerfreq}, "
        f"lowerres={args.lowerres}%"
    )

    # Открываем видео.
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames > 0:
        print(f"Video opened: {width}x{height}, {fps:.2f} FPS, {total_frames} frames")
    else:
        print(f"Video opened: {width}x{height}, {fps:.2f} FPS")

    # Подготавливаем запись выходного видео.
    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    # Хранилище событий.
    events: List[Dict[str, float]] = []

    # Состояние машины состояний.
    current_state = "empty"
    candidate_state = "empty"
    candidate_count = 0
    last_empty_time: Optional[float] = None

    # Для режима lowerfreq храним последний результат детекции.
    frame_idx = 0
    last_occupied_now = False
    last_person_boxes: List[Rect] = []

    # Основной цикл по кадрам.
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t_sec = frame_idx / fps

        # Если кадр подходит по частоте детекции - запускаем YOLO.
        # Иначе используем результат с предыдущего детектируемого кадра.
        if frame_idx % args.lowerfreq == 0:
            occupied_now, person_boxes = detect_people_in_roi(
                model=model,
                frame=frame,
                table_roi=table_roi,
                conf_thres=args.conf_thres,
                lowerres_percent=args.lowerres,
                device=device,
            )
            last_occupied_now = occupied_now
            last_person_boxes = person_boxes
        else:
            occupied_now = last_occupied_now
            person_boxes = last_person_boxes

        # Обновляем состояние и получаем события текущего шага.
        (
            current_state,
            candidate_state,
            candidate_count,
            last_empty_time,
            new_events,
        ) = update_state_machine(
            occupied_now=occupied_now,
            t_sec=t_sec,
            stable_frames=args.stable_frames,
            current_state=current_state,
            candidate_state=candidate_state,
            candidate_count=candidate_count,
            last_empty_time=last_empty_time,
        )

        # Добавляем новые события в общий список.
        if new_events:
            events.extend(new_events)

        # Рисуем визуализацию и записываем кадр.
        draw_overlay(frame, table_roi, current_state, person_boxes)
        writer.write(frame)

        # Опциональный live-preview.
        if args.show:
            cv2.imshow("Processing", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

        # Печать прогресса.
        if args.progress_every > 0 and frame_idx % args.progress_every == 0:
            if total_frames > 0:
                print(f"Processed {frame_idx}/{total_frames} frames")
            else:
                print(f"Processed {frame_idx} frames")

    # Освобождаем ресурсы.
    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    # Формируем DataFrame событий и сохраняем CSV.
    events_df = build_events_dataframe(events)
    events_df.to_csv(args.events, index=False)

    # Считаем целевую метрику.
    mean_delay = compute_mean_delay(events_df)
    sample_count = int((events_df["event"] == "approach_after_empty").sum())

    # Сохраняем отчет.
    write_report(args.report, mean_delay, sample_count)

    # Печатаем итог в консоль.
    if mean_delay is None:
        print("Mean delay: N/A (not enough events)")
    else:
        print(f"Mean delay between empty and next approach: {mean_delay:.2f} sec")

    print(f"Saved output video: {args.output}")
    print(f"Saved events log: {args.events}")
    print(f"Saved report: {args.report}")


if __name__ == "__main__":
    main()
