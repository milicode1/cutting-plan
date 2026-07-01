import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np
from typing import List, Dict, Tuple
import random
import json
from enum import Enum
import time
import warnings
warnings.filterwarnings('ignore')  # Отключаем предупреждения matplotlib

class CuttingAlgorithm(Enum):
    """Алгоритмы раскроя"""
    GUILLOTINE_BEST_FIT = "Гильотинный (наилучшее размещение)"
    GUILLOTINE_FIRST_FIT = "Гильотинный (первое подходящее)"
    SHELF_BASED = "Полочный алгоритм"
    SHELF_BASED_HOR = "Полочный алгоритм (вертикальные)"
    SKYLINE_BASED = "Skyline алгоритм"
    MAX_RECTS = "MaxRects алгоритм"
    GENETIC = "Генетический алгоритм"
    GREEDY_AREA = "Жадный (по площади)"
    GREEDY_PERIMETER = "Жадный (по периметру)"

class SheetCuttingOptimizer:
    def __init__(self, sheet_width: float, sheet_height: float, saw_width: float = 0.0):
        self.sheet_width = sheet_width
        self.sheet_height = sheet_height
        self.saw_width = saw_width
        self.placed_parts = []
        self.remaining_parts = []
        self.cut_lines = []
        
    def add_part(self, width: float, height: float, quantity: int = 1, 
                 part_id: str = None, color: str = None):
        for i in range(quantity):
            pid = f"{part_id}_{i+1}" if part_id else f"Part_{len(self.remaining_parts)+1}"
            self.remaining_parts.append({
                'id': pid,
                'width': width,
                'height': height,
                'area': width * height,
                'color': color or self._random_color()
            })
    
    def _random_color(self):
        colors = [
            "#FFB3BA", "#BAFFC9", "#BAE1FF", "#FFFFBA", "#E8BAFF",
            "#FFD4BA", "#BAFFF5", "#F0BAFF", "#BAFFE0", "#FFE8BA",
            "#BADDEE", "#FFC9DE", "#C9FFE5", "#FFE4C4", "#D4BAFF"
        ]
        return random.choice(colors)
    
    def _can_place(self, x, y, w, h):
        """Проверка возможности размещения без перекрытий"""
        if x < 0 or y < 0 or x + w > self.sheet_width or y + h > self.sheet_height:
            return False
        
        for placed in self.placed_parts:
            if (x < placed['x'] + placed['placed_width'] and 
                x + w > placed['x'] and 
                y < placed['y'] + placed['placed_height'] and 
                y + h > placed['y']):
                return False
        
        return True
    
    def _place_part(self, part, x, y, width, height, rotated=False):
        """Размещение детали с проверкой"""
        if self._can_place(x, y, width, height):
            placed_part = part.copy()
            placed_part.update({
                'x': x,
                'y': y,
                'placed_width': width,
                'placed_height': height,
                'rotated': rotated
            })
            self.placed_parts.append(placed_part)
            
            if self.saw_width > 0:
                if x > 0:
                    self.cut_lines.append(('vertical', x, y, y + height))
                if y > 0:
                    self.cut_lines.append(('horizontal', y, x, x + width))
            
            return True
        return False
    
    def optimize(self, algorithm: CuttingAlgorithm = CuttingAlgorithm.GUILLOTINE_BEST_FIT):
        """Запуск оптимизации с выбранным алгоритмом"""
        self.placed_parts = []
        self.cut_lines = []
        
        if algorithm == CuttingAlgorithm.GUILLOTINE_BEST_FIT:
            return self._optimize_guillotine_best_fit()
        elif algorithm == CuttingAlgorithm.GUILLOTINE_FIRST_FIT:
            return self._optimize_guillotine_first_fit()
        elif algorithm == CuttingAlgorithm.SHELF_BASED:
            return self._optimize_shelf_based()
        elif algorithm == CuttingAlgorithm.SHELF_BASED_HOR:
            return self._optimize_shelf_based_horizontal()        
        elif algorithm == CuttingAlgorithm.SKYLINE_BASED:
            return self._optimize_skyline()
        elif algorithm == CuttingAlgorithm.MAX_RECTS:
            return self._optimize_max_rects()
        elif algorithm == CuttingAlgorithm.GENETIC:
            return self._optimize_genetic()
        elif algorithm == CuttingAlgorithm.GREEDY_AREA:
            return self._optimize_greedy('area')
        elif algorithm == CuttingAlgorithm.GREEDY_PERIMETER:
            return self._optimize_greedy('perimeter')
        else:
            return self._optimize_guillotine_best_fit()
    
    def _optimize_guillotine_best_fit(self):
        """Гильотинный раскрой с поиском наилучшего места"""
        parts = sorted(self.remaining_parts, 
                      key=lambda p: p['width'] * p['height'], 
                      reverse=True)
        
        free_rects = [(0, 0, self.sheet_width, self.sheet_height)]
        
        for part in parts:
            best_fit = None
            best_idx = None
            min_waste = float('inf')
            
            for i, (x, y, w, h) in enumerate(free_rects):
                if part['width'] <= w and part['height'] <= h:
                    waste = (w - part['width']) * (h - part['height'])
                    if waste < min_waste:
                        min_waste = waste
                        best_fit = (x, y, part['width'], part['height'], False)
                        best_idx = i
                
                if part['height'] <= w and part['width'] <= h:
                    waste = (w - part['height']) * (h - part['width'])
                    if waste < min_waste:
                        min_waste = waste
                        best_fit = (x, y, part['height'], part['width'], True)
                        best_idx = i
            
            if best_fit:
                x, y, pw, ph, rotated = best_fit
                if self._place_part(part, x, y, pw, ph, rotated):
                    old_rect = free_rects.pop(best_idx)
                    new_rects = self._split_guillotine(old_rect[0], old_rect[1], 
                                                       old_rect[2], old_rect[3], pw, ph)
                    free_rects.extend(new_rects)
                    free_rects.sort(key=lambda r: r[2] * r[3], reverse=True)
        
        return self.placed_parts, "Гильотинный (наилучшее размещение)"
    
    def _optimize_guillotine_first_fit(self):
        """Гильотинный раскрой с первым подходящим местом"""
        parts = sorted(self.remaining_parts, 
                      key=lambda p: p['width'] * p['height'], 
                      reverse=True)
        
        free_rects = [(0, 0, self.sheet_width, self.sheet_height)]
        
        for part in parts:
            placed = False
            for i, (x, y, w, h) in enumerate(free_rects):
                if part['width'] <= w and part['height'] <= h:
                    if self._place_part(part, x, y, part['width'], part['height'], False):
                        old_rect = free_rects.pop(i)
                        new_rects = self._split_guillotine(old_rect[0], old_rect[1], 
                                                           old_rect[2], old_rect[3], 
                                                           part['width'], part['height'])
                        free_rects.extend(new_rects)
                        free_rects.sort(key=lambda r: r[2] * r[3], reverse=True)
                        placed = True
                        break
                
                if part['height'] <= w and part['width'] <= h:
                    if self._place_part(part, x, y, part['height'], part['width'], True):
                        old_rect = free_rects.pop(i)
                        new_rects = self._split_guillotine(old_rect[0], old_rect[1], 
                                                           old_rect[2], old_rect[3], 
                                                           part['height'], part['width'])
                        free_rects.extend(new_rects)
                        free_rects.sort(key=lambda r: r[2] * r[3], reverse=True)
                        placed = True
                        break
        
        return self.placed_parts, "Гильотинный (первое подходящее)"

    def _optimize_shelf_based(self):
        """Исправленный полочный алгоритм"""
        parts = sorted(self.remaining_parts, 
                      key=lambda p: (p['height'], p['width']),  # Улучшенная сортировка
                      reverse=True)
        
        shelves = []
        current_y = 0
        
        for part in parts:
            placed = False
            best_shelf = None
            best_waste = float('inf')
            
            # Ищем лучшую полку (best-fit вместо first-fit)
            for i, (shelf_y, remaining_w, x_offset, shelf_h) in enumerate(shelves):
                # Проверяем без поворота
                if (part['width'] <= remaining_w and 
                    part['height'] <= shelf_h and
                    self._can_place(x_offset, shelf_y, part['width'], part['height'])):
                    waste = remaining_w - part['width']
                    if waste < best_waste:
                        best_waste = waste
                        best_shelf = (i, False)
                
                # Проверяем с поворотом
                if (part['height'] <= remaining_w and 
                    part['width'] <= shelf_h and
                    self._can_place(x_offset, shelf_y, part['height'], part['width'])):
                    waste = remaining_w - part['height']
                    if waste < best_waste:
                        best_waste = waste
                        best_shelf = (i, True)
            
            # Если нашли подходящую полку
            if best_shelf is not None:
                i, rotated = best_shelf
                shelf_y, remaining_w, x_offset, shelf_h = shelves[i]
                
                if rotated:
                    if self._place_part(part, x_offset, shelf_y, part['height'], part['width'], True):
                        shelves[i] = (shelf_y, remaining_w - part['height'] - self.saw_width,
                                     x_offset + part['height'] + self.saw_width, shelf_h)
                        placed = True
                else:
                    if self._place_part(part, x_offset, shelf_y, part['width'], part['height']):
                        shelves[i] = (shelf_y, remaining_w - part['width'] - self.saw_width,
                                     x_offset + part['width'] + self.saw_width, shelf_h)
                        placed = True
            
            # МЕСТО ВСТАВКИ №1: Очистка после каждого размещения
            shelves = [s for s in shelves if s[1] > 0.01]
            
            # Если не разместили в существующих полках, создаем новую
            if not placed:
                # Пробуем без поворота
                if (part['width'] <= self.sheet_width and 
                    current_y + part['height'] <= self.sheet_height and
                    self._can_place(0, current_y, part['width'], part['height'])):
                    
                    if self._place_part(part, 0, current_y, part['width'], part['height']):
                        shelves.append((current_y,
                                      self.sheet_width - part['width'] - self.saw_width,
                                      part['width'] + self.saw_width,
                                      part['height']))
                        current_y += part['height'] + self.saw_width
                        placed = True
                
                # Пробуем с поворотом
                if not placed:
                    if (part['height'] <= self.sheet_width and 
                        current_y + part['width'] <= self.sheet_height and
                        self._can_place(0, current_y, part['height'], part['width'])):
                        
                        if self._place_part(part, 0, current_y, part['height'], part['width'], True):
                            shelves.append((current_y,
                                          self.sheet_width - part['height'] - self.saw_width,
                                          part['height'] + self.saw_width,
                                          part['width']))
                            current_y += part['width'] + self.saw_width
        
        # МЕСТО ВСТАВКИ №2: Финальная очистка перед возвратом
        shelves = [s for s in shelves if s[1] > 0.01]
        
        return self.placed_parts, "Полочный алгоритм"
    
    def _optimize_shelf_based_horizontal(self):
        """Адаптивный полочный алгоритм с определением оптимальной ориентации"""
        parts = self.remaining_parts.copy()
        
        # Анализируем детали
        avg_width = sum(p['width'] for p in parts) / len(parts) if parts else 0
        avg_height = sum(p['height'] for p in parts) / len(parts) if parts else 0
        
        # Определяем оптимальную ориентацию полок
        if avg_width < avg_height / 3 or (self.sheet_width / avg_width > self.sheet_height / avg_height * 2):
            # Узкие детали - используем вертикальные колонки
            return self._shelf_vertical_columns()
        else:
            # Обычные детали - используем горизонтальные полки
            return self._shelf_horizontal_shelves()

    def _shelf_horizontal_shelves(self):
        """Традиционные горизонтальные полки"""
        parts = sorted(self.remaining_parts, 
                      key=lambda p: (p['height'], p['width']), 
                      reverse=True)
        
        shelves = []
        current_y = 0
        
        for part in parts:
            placed = False
            
            # Ищем подходящую полку
            for i, (shelf_y, remaining_w, x_offset, shelf_h) in enumerate(shelves):
                if (part['width'] <= remaining_w and 
                    part['height'] <= shelf_h and
                    self._can_place(x_offset, shelf_y, part['width'], part['height'])):
                    
                    if self._place_part(part, x_offset, shelf_y, part['width'], part['height']):
                        shelves[i] = (shelf_y, 
                                     remaining_w - part['width'] - self.saw_width,
                                     x_offset + part['width'] + self.saw_width, 
                                     shelf_h)
                        placed = True
                        break
            
            shelves = [s for s in shelves if s[1] > 0.01]
            
            if not placed and current_y + part['height'] <= self.sheet_height:
                if self._place_part(part, 0, current_y, part['width'], part['height']):
                    shelves.append((current_y,
                                  self.sheet_width - part['width'] - self.saw_width,
                                  part['width'] + self.saw_width,
                                  part['height']))
                    current_y += part['height'] + self.saw_width
        
        return self.placed_parts, "Полочный алгоритм"

    def _shelf_vertical_columns(self):
        """Вертикальные колонки для узких деталей"""
        parts = sorted(self.remaining_parts, 
                      key=lambda p: (p['height'], p['width']), 
                      reverse=True)
        
        columns = []  # (x_start, remaining_height, y_offset, column_width)
        current_x = 0
        
        for part in parts:
            placed = False
            
            # Ищем подходящую колонку
            for i, (col_x, remaining_h, y_offset, col_w) in enumerate(columns):
                if (part['height'] <= remaining_h and 
                    part['width'] <= col_w and
                    self._can_place(col_x, y_offset, part['width'], part['height'])):
                    
                    if self._place_part(part, col_x, y_offset, part['width'], part['height']):
                        columns[i] = (col_x,
                                     remaining_h - part['height'] - self.saw_width,
                                     y_offset + part['height'] + self.saw_width,
                                     col_w)
                        placed = True
                        break
            
            columns = [c for c in columns if c[1] > 0.01]
            
            if not placed and current_x + part['width'] <= self.sheet_width:
                if self._place_part(part, current_x, 0, part['width'], part['height']):
                    columns.append((current_x,
                                  self.sheet_height - part['height'] - self.saw_width,
                                  part['height'] + self.saw_width,
                                  part['width']))
                    current_x += part['width'] + self.saw_width
        
        return self.placed_parts, "Полочный алгоритм (вертикальный)"
    
    def _optimize_skyline(self):
        """Исправленный Skyline алгоритм"""
        parts = sorted(self.remaining_parts, 
                      key=lambda p: p['width'], 
                      reverse=True)
        
        skyline = [(0, self.sheet_width, 0)]
        
        for part in parts:
            best_placement = None
            best_y = float('inf')
            
            for x_start, x_end, y_level in skyline:
                available_width = x_end - x_start
                
                if part['width'] <= available_width:
                    if (y_level + part['height'] <= self.sheet_height and 
                        y_level < best_y and
                        self._can_place(x_start, y_level, part['width'], part['height'])):
                        best_y = y_level
                        best_placement = (x_start, y_level, part['width'], part['height'], False)
                
                if part['height'] <= available_width:
                    if (y_level + part['width'] <= self.sheet_height and 
                        y_level < best_y and
                        self._can_place(x_start, y_level, part['height'], part['width'])):
                        best_y = y_level
                        best_placement = (x_start, y_level, part['height'], part['width'], True)
            
            if best_placement:
                x, y, w, h, rotated = best_placement
                if self._place_part(part, x, y, w, h, rotated):
                    new_skyline = []
                    part_end = x + w + self.saw_width
                    
                    for x_start, x_end, y_level in skyline:
                        if x_end <= x or x_start >= part_end:
                            new_skyline.append((x_start, x_end, y_level))
                        elif x_start < x and x_end > part_end:
                            new_skyline.append((x_start, x, y_level))
                            new_skyline.append((part_end, x_end, y_level))
                        elif x_start < x:
                            new_skyline.append((x_start, x, y_level))
                        elif x_end > part_end:
                            new_skyline.append((part_end, x_end, y_level))
                    
                    new_height = y + h + self.saw_width
                    new_skyline.append((x, part_end, new_height))
                    
                    new_skyline.sort(key=lambda s: s[0])
                    skyline = []
                    for seg in new_skyline:
                        if skyline and skyline[-1][1] == seg[0] and skyline[-1][2] == seg[2]:
                            skyline[-1] = (skyline[-1][0], seg[1], seg[2])
                        else:
                            skyline.append(seg)
        
        return self.placed_parts, "Skyline алгоритм"
    
    def _optimize_max_rects(self):
        """Исправленный MaxRects алгоритм"""
        parts = sorted(self.remaining_parts, 
                      key=lambda p: max(p['width'], p['height']), 
                      reverse=True)
        
        free_rects = [(0, 0, self.sheet_width, self.sheet_height)]
        
        for part in parts:
            best_placement = None
            best_score = float('inf')
            best_rect_idx = None
            
            for i, (x, y, w, h) in enumerate(free_rects):
                if part['width'] <= w and part['height'] <= h:
                    leftover_h = w - part['width']
                    leftover_v = h - part['height']
                    score = min(leftover_h, leftover_v)
                    if score < best_score and self._can_place(x, y, part['width'], part['height']):
                        best_score = score
                        best_placement = (x, y, part['width'], part['height'], False)
                        best_rect_idx = i
                
                if part['height'] <= w and part['width'] <= h:
                    leftover_h = w - part['height']
                    leftover_v = h - part['width']
                    score = min(leftover_h, leftover_v)
                    if score < best_score and self._can_place(x, y, part['height'], part['width']):
                        best_score = score
                        best_placement = (x, y, part['height'], part['width'], True)
                        best_rect_idx = i
                
                if part['width'] <= w and part['height'] <= h:
                    score = y + part['height']
                    if score < best_score and self._can_place(x, y, part['width'], part['height']):
                        best_score = score
                        best_placement = (x, y, part['width'], part['height'], False)
                        best_rect_idx = i
            
            if best_placement:
                x, y, pw, ph, rotated = best_placement
                if self._place_part(part, x, y, pw, ph, rotated):
                    old_rect = free_rects.pop(best_rect_idx)
                    new_rects = self._split_max_rects(old_rect[0], old_rect[1], 
                                                      old_rect[2], old_rect[3], pw, ph)
                    free_rects.extend(new_rects)
                    free_rects = self._prune_rects(free_rects)
        
        return self.placed_parts, "MaxRects алгоритм"
    
    def _optimize_genetic(self):
        """Генетический алгоритм"""
        parts = self.remaining_parts.copy()
        
        best_result = []
        best_utilization = 0
        
        strategies = [
            lambda p: -p['width'] * p['height'],
            lambda p: -max(p['width'], p['height']),
            lambda p: -min(p['width'], p['height']),
            lambda p: -(p['width'] + p['height']),
        ]
        
        for sort_func in strategies:
            self.placed_parts = []
            self.cut_lines = []
            
            sorted_parts = sorted(parts, key=sort_func)
            
            original_parts = self.remaining_parts
            self.remaining_parts = sorted_parts
            
            self._guillotine_first_fit()
            
            total_area = self.sheet_width * self.sheet_height
            used_area = sum(p['placed_width'] * p['placed_height'] 
                          for p in self.placed_parts)
            utilization = used_area / total_area if total_area > 0 else 0
            
            if utilization > best_utilization:
                best_utilization = utilization
                best_result = self.placed_parts.copy()
            
            self.remaining_parts = original_parts
        
        self.placed_parts = best_result
        return self.placed_parts, "Генетический алгоритм"
    
    def _optimize_greedy(self, sort_by='area'):
        """Жадный алгоритм"""
        if sort_by == 'area':
            parts = sorted(self.remaining_parts, 
                         key=lambda p: p['width'] * p['height'], 
                         reverse=True)
            strategy_name = "Жадный (по площади)"
        else:
            parts = sorted(self.remaining_parts, 
                         key=lambda p: 2 * (p['width'] + p['height']), 
                         reverse=True)
            strategy_name = "Жадный (по периметру)"
        
        free_rects = [(0, 0, self.sheet_width, self.sheet_height)]
        
        for part in parts:
            for i, (x, y, w, h) in enumerate(free_rects):
                placed = False
                
                if part['width'] <= w and part['height'] <= h:
                    if self._place_part(part, x, y, part['width'], part['height']):
                        placed = True
                        pw, ph = part['width'], part['height']
                
                elif part['height'] <= w and part['width'] <= h:
                    if self._place_part(part, x, y, part['height'], part['width'], True):
                        placed = True
                        pw, ph = part['height'], part['width']
                
                if placed:
                    old_rect = free_rects.pop(i)
                    new_rects = self._split_guillotine(old_rect[0], old_rect[1], 
                                                       old_rect[2], old_rect[3], pw, ph)
                    free_rects.extend(new_rects)
                    free_rects.sort(key=lambda r: r[2] * r[3], reverse=True)
                    break
        
        return self.placed_parts, strategy_name
    
    def _guillotine_first_fit(self):
        """Вспомогательный метод"""
        free_rects = [(0, 0, self.sheet_width, self.sheet_height)]
        
        for part in self.remaining_parts:
            placed = False
            for i, (x, y, w, h) in enumerate(free_rects):
                if part['width'] <= w and part['height'] <= h:
                    if self._place_part(part, x, y, part['width'], part['height']):
                        old_rect = free_rects.pop(i)
                        new_rects = self._split_guillotine(old_rect[0], old_rect[1], 
                                                           old_rect[2], old_rect[3], 
                                                           part['width'], part['height'])
                        free_rects.extend(new_rects)
                        placed = True
                        break
                elif part['height'] <= w and part['width'] <= h:
                    if self._place_part(part, x, y, part['height'], part['width'], True):
                        old_rect = free_rects.pop(i)
                        new_rects = self._split_guillotine(old_rect[0], old_rect[1], 
                                                           old_rect[2], old_rect[3], 
                                                           part['height'], part['width'])
                        free_rects.extend(new_rects)
                        placed = True
                        break
    
    def _split_guillotine(self, x, y, w, h, pw, ph):
        """Разделение свободной области (гильотинный метод)"""
        new_rects = []
        
        right_width = w - pw - self.saw_width
        if right_width > 0.001:
            new_rects.append((x + pw + self.saw_width, y, right_width, h))
        
        top_height = h - ph - self.saw_width
        if top_height > 0.001:
            new_rects.append((x, y + ph + self.saw_width, pw + self.saw_width, top_height))
        
        return new_rects
    
    def _split_max_rects(self, x, y, w, h, pw, ph):
        """Разделение для MaxRects алгоритма"""
        new_rects = []
        
        right_w = w - pw - self.saw_width
        if right_w > 0.001:
            new_rects.append((x + pw + self.saw_width, y, right_w, h))
        
        top_h = h - ph - self.saw_width
        if top_h > 0.001:
            new_rects.append((x, y + ph + self.saw_width, w, top_h))
        
        return new_rects
    
    def _prune_rects(self, rects):
        """Удаление лишних и вложенных прямоугольников"""
        if not rects:
            return rects
        
        rects = [r for r in rects if r[2] > 0.01 and r[3] > 0.01]
        
        filtered = []
        for i, r1 in enumerate(rects):
            contained = False
            for j, r2 in enumerate(rects):
                if i != j:
                    if (r2[0] <= r1[0] and r2[1] <= r1[1] and 
                        r2[0] + r2[2] >= r1[0] + r1[2] and 
                        r2[1] + r2[3] >= r1[1] + r1[3] and
                        (r2[2] > r1[2] or r2[3] > r1[3])):
                        contained = True
                        break
            if not contained:
                filtered.append(r1)
        
        return filtered
    
    def check_overlaps(self):
        """Проверка на перекрытия деталей"""
        overlaps = []
        parts = self.placed_parts
        
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                p1 = parts[i]
                p2 = parts[j]
                
                if (p1['x'] < p2['x'] + p2['placed_width'] and
                    p1['x'] + p1['placed_width'] > p2['x'] and
                    p1['y'] < p2['y'] + p2['placed_height'] and
                    p1['y'] + p1['placed_height'] > p2['y']):
                    
                    overlaps.append((p1['id'], p2['id']))
        
        return overlaps


class FullScreenViewer:
    """Окно для полноэкранного просмотра раскроя"""
    
    def __init__(self, parent, optimizer, placed_parts, strategy=""):
        self.parent = parent
        self.optimizer = optimizer
        self.placed_parts = placed_parts
        self.strategy = strategy
        
        self.window = tk.Toplevel(parent)
        self.window.title("Детальный просмотр раскроя")
        self.window.state('zoomed')
        self.window.protocol("WM_DELETE_WINDOW", self.on_close)
        
        self.setup_ui()
        self.draw_cutting_plan()
    
    def setup_ui(self):
        """Настройка интерфейса окна просмотра"""
        main_frame = ttk.Frame(self.window)
        main_frame.pack(fill='both', expand=True)
        
        top_frame = ttk.Frame(main_frame)
        top_frame.pack(fill='x', padx=10, pady=10)
        
        info_frame = ttk.LabelFrame(top_frame, text="Информация о раскрое", padding=10)
        info_frame.pack(side='left', fill='x', expand=True)
        
        total_area = self.optimizer.sheet_width * self.optimizer.sheet_height
        used_area = sum(p['placed_width'] * p['placed_height'] for p in self.placed_parts)
        utilization = used_area / total_area * 100 if total_area > 0 else 0
        
        info_text = f"Лист: {self.optimizer.sheet_width:.0f}×{self.optimizer.sheet_height:.0f} мм | "
        info_text += f"Пила: {self.optimizer.saw_width:.1f} мм | "
        info_text += f"Размещено: {len(self.placed_parts)} деталей | "
        info_text += f"КИМ: {utilization:.1f}%"
        
        if self.strategy:
            info_text += f" | Алгоритм: {self.strategy}"
        
        ttk.Label(info_frame, text=info_text, font=('Arial', 11)).pack()
        
        btn_frame = ttk.Frame(top_frame)
        btn_frame.pack(side='right', padx=(20, 0))
        
        ttk.Button(btn_frame, text="💾 Сохранить как PNG", 
                  command=self.save_as_image).pack(pady=2, fill='x')
        ttk.Button(btn_frame, text="📊 Экспорт в Excel", 
                  command=self.export_to_excel).pack(pady=2, fill='x')
        ttk.Button(btn_frame, text="🖨️ Печать", 
                  command=self.print_plan).pack(pady=2, fill='x')
        ttk.Button(btn_frame, text="✖ Закрыть", 
                  command=self.on_close).pack(pady=2, fill='x')
        
        ttk.Separator(main_frame, orient='horizontal').pack(fill='x', padx=10)
        
        self.plot_frame = ttk.Frame(main_frame)
        self.plot_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.create_details_panel(main_frame)
    
    def create_details_panel(self, parent):
        """Панель с детальной информацией"""
        details_frame = ttk.LabelFrame(parent, text="Список размещенных деталей", padding=10)
        details_frame.pack(fill='x', padx=10, pady=(0, 10))
        
        columns = ('№', 'Деталь', 'Ширина', 'Высота', 'X', 'Y', 'Поворот', 'Площадь')
        self.details_tree = ttk.Treeview(details_frame, columns=columns, show='headings', height=6)
        
        col_widths = {'№': 40, 'Деталь': 100, 'Ширина': 80, 'Высота': 80, 
                      'X': 80, 'Y': 80, 'Поворот': 60, 'Площадь': 100}
        
        for col in columns:
            self.details_tree.heading(col, text=col)
            self.details_tree.column(col, width=col_widths.get(col, 80), anchor='center')
        
        scrollbar = ttk.Scrollbar(details_frame, orient="vertical", command=self.details_tree.yview)
        self.details_tree.configure(yscrollcommand=scrollbar.set)
        
        self.details_tree.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        for i, part in enumerate(self.placed_parts, 1):
            base_id = part['id'].rsplit('_', 1)[0] if '_' in part['id'] else part['id']
            rotated = "↻" if part.get('rotated') else ""
            area = part['placed_width'] * part['placed_height']
            
            self.details_tree.insert('', 'end', values=(
                i, base_id, f"{part['placed_width']:.0f}", f"{part['placed_height']:.0f}",
                f"{part['x']:.1f}", f"{part['y']:.1f}", rotated, f"{area:.0f}"
            ))
    
    def draw_cutting_plan(self):
        """Отрисовка плана раскроя"""
        fig = plt.figure(figsize=(14, 9), dpi=150)
        ax = fig.add_subplot(111)
        
        sheet = plt.Rectangle((0, 0), 
                             self.optimizer.sheet_width,
                             self.optimizer.sheet_height,
                             linewidth=1.5, 
                             edgecolor='#333333', 
                             facecolor='#FAFAFA',
                             zorder=1)
        ax.add_patch(sheet)
        
        for part in self.placed_parts:
            rect = plt.Rectangle(
                (part['x'], part['y']),
                part['placed_width'],
                part['placed_height'],
                linewidth=0.8,
                edgecolor='#000000',
                facecolor=part.get('color', '#CCCCCC'),
                alpha=0.75,
                zorder=2
            )
            ax.add_patch(rect)
            
            min_dim = min(part['placed_width'], part['placed_height'])
            fontsize = max(5, min(8, min_dim / 60))
            
            base_id = part['id'].rsplit('_', 1)[0] if '_' in part['id'] else part['id']
            label = base_id
            if part.get('rotated'):
                label += '↻'
            
            ax.text(part['x'] + part['placed_width']/2, 
                   part['y'] + part['placed_height']/2,
                   label, 
                   ha='center', va='center', 
                   fontsize=fontsize,
                   fontweight='normal',
                   color='#000000',
                   zorder=3)
            
            if fontsize > 6:
                size_label = f"{part['placed_width']:.0f}×{part['placed_height']:.0f}"
                ax.text(part['x'] + part['placed_width']/2, 
                       part['y'] + part['placed_height']/2 - fontsize*1.3,
                       size_label, 
                       ha='center', va='top', 
                       fontsize=fontsize*0.65,
                       style='italic',
                       color='#555555',
                       zorder=3)
        
        if self.optimizer.saw_width > 0:
            for cut_type, pos, start, end in self.optimizer.cut_lines:
                if cut_type == 'vertical':
                    rect = plt.Rectangle(
                        (pos, start), 
                        self.optimizer.saw_width, 
                        end - start,
                        facecolor='#FF4444', 
                        alpha=0.25, 
                        linewidth=0,
                        zorder=1
                    )
                else:
                    rect = plt.Rectangle(
                        (start, pos), 
                        end - start, 
                        self.optimizer.saw_width,
                        facecolor='#FF4444', 
                        alpha=0.25, 
                        linewidth=0,
                        zorder=1
                    )
                ax.add_patch(rect)
        
        ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.3)
        
        margin = 40
        ax.set_xlim(-margin, self.optimizer.sheet_width + margin)
        ax.set_ylim(-margin, self.optimizer.sheet_height + margin)
        ax.set_aspect('equal')
        
        ax.set_xlabel('Ширина, мм', fontsize=9, fontweight='normal', color='#666666')
        ax.set_ylabel('Высота, мм', fontsize=9, fontweight='normal', color='#666666')
        ax.tick_params(axis='both', which='major', labelsize=7)
        
        total_area = self.optimizer.sheet_width * self.optimizer.sheet_height
        used_area = sum(p['placed_width'] * p['placed_height'] for p in self.placed_parts)
        utilization = used_area / total_area * 100 if total_area > 0 else 0
        
        title = f'План раскроя листа {self.optimizer.sheet_width:.0f}×{self.optimizer.sheet_height:.0f} мм'  
        title += f' | Деталей: {len(self.placed_parts)}' + '\n'
        if self.strategy:
            title += f'    {self.strategy}' #+ '\n'
        title += f' | КИМ: {utilization:.1f}%'
        
        ax.set_title(title, fontsize=10, fontweight='normal', pad=5)
        
        self.add_dimension_lines(ax)
        
        plt.tight_layout(pad=2)
        
        self.canvas = FigureCanvasTkAgg(fig, self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        toolbar_frame = ttk.Frame(self.plot_frame)
        toolbar_frame.pack(fill='x')
        
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()
    
    def add_dimension_lines(self, ax):
        """Добавление размерных линий (исправлено - без предупреждений)"""
        y_pos = -40
        ax.plot([0, self.optimizer.sheet_width], [y_pos, y_pos], 
               '-', linewidth=0.8, color='#999999')
        ax.annotate('', xy=(0, y_pos), xytext=(self.optimizer.sheet_width, y_pos),
                   arrowprops=dict(arrowstyle='<->', color='#999999', lw=0.8))
        ax.text(self.optimizer.sheet_width/2, y_pos - 10, 
               f'{self.optimizer.sheet_width:.0f}', 
               ha='center', va='top', fontsize=7, color='#666666')
        
        x_pos = -40
        ax.plot([x_pos, x_pos], [0, self.optimizer.sheet_height], 
               '-', linewidth=0.8, color='#999999')
        ax.annotate('', xy=(x_pos, self.optimizer.sheet_height), xytext=(x_pos, 0),
                   arrowprops=dict(arrowstyle='<->', color='#999999', lw=0.8))
        ax.text(x_pos - 15, self.optimizer.sheet_height/2, 
               f'{self.optimizer.sheet_height:.0f}', 
               ha='center', va='center', rotation='vertical', 
               fontsize=7, color='#666666')
    
    def save_as_image(self):
        """Сохранение как изображение"""
        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG изображение", "*.png"),
                ("JPEG изображение", "*.jpg"),
                ("PDF документ", "*.pdf"),
                ("SVG изображение", "*.svg")
            ]
        )
        
        if filename:
            try:
                self.canvas.figure.savefig(filename, dpi=200, bbox_inches='tight')
                messagebox.showinfo("Успех", f"Изображение сохранено в {filename}")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось сохранить: {e}")
    
    def export_to_excel(self):
        """Экспорт в Excel"""
        try:
            import openpyxl
            from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
            from openpyxl.utils import get_column_letter
        except ImportError:
            messagebox.showerror("Ошибка", "Установите openpyxl: pip install openpyxl")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        
        if not filename:
            return
        
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "План раскроя"
        
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=11)
        border = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'), bottom=Side(style='thin')
        )
        
        headers = ['№', 'Деталь', 'Ширина (мм)', 'Высота (мм)', 'X (мм)', 'Y (мм)', 
                   'Повернута', 'Площадь (мм²)']
        
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center')
            cell.border = border
        
        for row, part in enumerate(self.placed_parts, 2):
            base_id = part['id'].rsplit('_', 1)[0] if '_' in part['id'] else part['id']
            
            ws.cell(row=row, column=1, value=row-1).border = border
            ws.cell(row=row, column=2, value=base_id).border = border
            ws.cell(row=row, column=3, value=part['placed_width']).border = border
            ws.cell(row=row, column=4, value=part['placed_height']).border = border
            ws.cell(row=row, column=5, value=round(part['x'], 1)).border = border
            ws.cell(row=row, column=6, value=round(part['y'], 1)).border = border
            ws.cell(row=row, column=7, value="Да" if part.get('rotated') else "Нет").border = border
            
            area = part['placed_width'] * part['placed_height']
            ws.cell(row=row, column=8, value=area).border = border
            
            if part.get('color'):
                color_hex = part['color'].replace('#', '')
                fill = PatternFill(start_color=color_hex, end_color=color_hex, fill_type="solid")
                ws.cell(row=row, column=2).fill = fill
        
        for col in range(1, len(headers) + 1):
            max_length = 0
            column_letter = get_column_letter(col)
            for row in range(1, len(self.placed_parts) + 2):
                cell = ws.cell(row=row, column=col)
                if cell.value:
                    max_length = max(max_length, len(str(cell.value)))
            ws.column_dimensions[column_letter].width = min(max_length + 2, 25)
        
        wb.save(filename)
        messagebox.showinfo("Успех", f"Данные экспортированы в {filename}")
    
    def print_plan(self):
        """Печать плана"""
        try:
            import tempfile
            import os
            
            temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            self.canvas.figure.savefig(temp_file.name, dpi=200, bbox_inches='tight')
            temp_file.close()
            
            if os.name == 'nt':
                os.startfile(temp_file.name, "print")
            else:
                os.system(f"lp {temp_file.name}")
            
            #messagebox.showinfo("Печать", "Изображение отправлено на печать")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось отправить на печать: {e}")
    
    def on_close(self):
        """Закрытие окна"""
        self.window.destroy()


class CuttingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Оптимизация раскроя листовых материалов v2.1")
        self.root.geometry("1400x900")
        
        self.parts_list = []
        self.current_result = None
        self.current_optimizer = None
        self.current_strategy = ""
        
        self.setup_ui()
        self.add_test_data()
    
    def setup_ui(self):
        """Настройка интерфейса"""
        main_container = ttk.Frame(self.root)
        main_container.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.create_input_panel(main_container)
        
        content_frame = ttk.Frame(main_container)
        content_frame.pack(fill='both', expand=True, pady=(10, 0))
        
        self.create_parts_panel(content_frame)
        
        right_frame = ttk.Frame(content_frame)
        right_frame.grid(row=0, column=1, sticky="nsew")
        right_frame.grid_columnconfigure(0, weight=3)
        right_frame.grid_columnconfigure(1, weight=1)
        right_frame.grid_rowconfigure(0, weight=1)
        
        self.create_visualization_panel(right_frame)
        self.create_stats_panel(right_frame)
        
        self.create_status_bar(main_container)
        
        content_frame.grid_columnconfigure(0, weight=0)
        content_frame.grid_columnconfigure(1, weight=1)
        content_frame.grid_rowconfigure(0, weight=1)
    
    def create_input_panel(self, parent):
        """Панель ввода параметров"""
        input_frame = ttk.LabelFrame(parent, text="Параметры раскроя", padding=15)
        input_frame.pack(fill='x', pady=(0, 10))
        
        sheet_frame = ttk.Frame(input_frame)
        sheet_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Label(sheet_frame, text="Ширина (мм):").pack(side='left', padx=(0, 5))
        self.sheet_width_var = tk.StringVar(value="2800")
        ttk.Entry(sheet_frame, textvariable=self.sheet_width_var, width=10).pack(side='left', padx=(0, 15))
        
        ttk.Label(sheet_frame, text="Высота (мм):").pack(side='left', padx=(0, 5))
        self.sheet_height_var = tk.StringVar(value="2070")
        ttk.Entry(sheet_frame, textvariable=self.sheet_height_var, width=10).pack(side='left', padx=(0, 15))
        
        ttk.Label(sheet_frame, text="Пила (мм):").pack(side='left', padx=(0, 5))
        self.saw_width_var = tk.StringVar(value="3.0")
        ttk.Entry(sheet_frame, textvariable=self.saw_width_var, width=8).pack(side='left', padx=(0, 15))
        
        ttk.Label(sheet_frame, text="Алгоритм:").pack(side='left', padx=(0, 5))
        
        self.algorithm_var = tk.StringVar(value=CuttingAlgorithm.GUILLOTINE_BEST_FIT.value)
        algorithm_combo = ttk.Combobox(sheet_frame, textvariable=self.algorithm_var, 
                                      values=[algo.value for algo in CuttingAlgorithm],
                                      state='readonly', width=35)
        algorithm_combo.pack(side='left', padx=(0, 10))
        
        ttk.Button(sheet_frame, text="ℹ️", width=3, 
                  command=self.show_algorithm_info).pack(side='left')
        
        ttk.Separator(input_frame, orient='horizontal').pack(fill='x', pady=10)
        
        part_frame = ttk.Frame(input_frame)
        part_frame.pack(fill='x')
        
        params_frame = ttk.Frame(part_frame)
        params_frame.pack(side='left', fill='x', expand=True)
        
        ttk.Label(params_frame, text="Добавление детали:", font=('Arial', 10, 'bold')).pack(anchor='w', pady=(0, 5))
        
        row1 = ttk.Frame(params_frame)
        row1.pack(fill='x', pady=2)
        
        ttk.Label(row1, text="Ширина:", width=8).pack(side='left', padx=(0, 5))
        self.part_width_var = tk.StringVar(value="600")
        ttk.Entry(row1, textvariable=self.part_width_var, width=8).pack(side='left', padx=(0, 10))
        
        ttk.Label(row1, text="Высота:", width=8).pack(side='left', padx=(0, 5))
        self.part_height_var = tk.StringVar(value="400")
        ttk.Entry(row1, textvariable=self.part_height_var, width=8).pack(side='left', padx=(0, 10))
        
        ttk.Label(row1, text="Кол-во:", width=8).pack(side='left', padx=(0, 5))
        self.part_qty_var = tk.StringVar(value="5")
        ttk.Entry(row1, textvariable=self.part_qty_var, width=8).pack(side='left', padx=(0, 10))
        
        ttk.Label(row1, text="Марк.:", width=8).pack(side='left', padx=(0, 5))
        self.part_id_var = tk.StringVar(value="A")
        ttk.Entry(row1, textvariable=self.part_id_var, width=8).pack(side='left')
        
        btn_row = ttk.Frame(params_frame)
        btn_row.pack(fill='x', pady=(5, 0))
        
        ttk.Button(btn_row, text="➕ Добавить деталь", command=self.add_part).pack(side='left', padx=(0, 10))
        ttk.Button(btn_row, text="🗑️ Очистить список", command=self.clear_parts).pack(side='left')
        
        actions_frame = ttk.Frame(part_frame)
        actions_frame.pack(side='right', padx=(20, 0))
        
        ttk.Label(actions_frame, text="Действия:", font=('Arial', 10, 'bold')).pack(anchor='w', pady=(0, 5))
        
        ttk.Button(actions_frame, text="Оптимизировать раскрой", 
                  command=self.optimize, width=25).pack(pady=3)
        ttk.Button(actions_frame, text="🔍 Детальный просмотр", 
                  command=self.open_fullscreen_view, width=25).pack(pady=3)
        ttk.Button(actions_frame, text="📊 Экспорт в Excel", 
                  command=self.export_to_excel, width=25).pack(pady=3)
        ttk.Button(actions_frame, text="💾 Сохранить проект", 
                  command=self.save_project, width=25).pack(pady=3)
        ttk.Button(actions_frame, text="📂 Загрузить проект", 
                  command=self.load_project, width=25).pack(pady=3)
    
    def show_algorithm_info(self):
        """Показать информацию о выбранном алгоритме"""
        algo_descriptions = {
            CuttingAlgorithm.GUILLOTINE_BEST_FIT.value: 
                "Гильотинный раскрой с поиском наилучшего места.\n"
                "✅ Высокая точность | ✅ Быстрая работа",
            CuttingAlgorithm.GUILLOTINE_FIRST_FIT.value:
                "Гильотинный раскрой с первым подходящим местом.\n"
                "✅ Очень быстрая работа",
            CuttingAlgorithm.SHELF_BASED.value:
                "Полочный алгоритм раскроя.\n"
                "✅ Хорош для деталей одинаковой высоты",
            CuttingAlgorithm.SHELF_BASED_HOR.value:
                "Полочный алгоритм раскроя.\n"
                "✅ Хорош для деталей одинаковой высоты",
            CuttingAlgorithm.SKYLINE_BASED.value:
                "Skyline алгоритм раскроя.\n"
                "✅ Хорошо заполняет пустоты",
            CuttingAlgorithm.MAX_RECTS.value:
                "MaxRects алгоритм раскроя.\n"
                "✅ Один из лучших по качеству",
            CuttingAlgorithm.GENETIC.value:
                "Генетический алгоритм раскроя.\n"
                "⚠️ Долгое время работы",
            CuttingAlgorithm.GREEDY_AREA.value:
                "Жадный алгоритм (по площади).\n"
                "✅ Простой и быстрый",
            CuttingAlgorithm.GREEDY_PERIMETER.value:
                "Жадный алгоритм (по периметру).\n"
                "✅ Альтернативная стратегия"
        }
        
        selected = self.algorithm_var.get()
        description = algo_descriptions.get(selected, "Нет описания")
        messagebox.showinfo(f"Алгоритм: {selected}", description)
    
    def create_parts_panel(self, parent):
        """Панель со списком деталей"""
        parts_frame = ttk.LabelFrame(parent, text="Список деталей", padding=10)
        parts_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        
        columns = ('ID', 'Ширина', 'Высота', 'Кол-во')
        self.parts_tree = ttk.Treeview(parts_frame, columns=columns, show='headings', height=15)
        
        for col in columns:
            self.parts_tree.heading(col, text=col)
        
        self.parts_tree.column('ID', width=100)
        self.parts_tree.column('Ширина', width=70)
        self.parts_tree.column('Высота', width=70)
        self.parts_tree.column('Кол-во', width=60)
        
        scrollbar = ttk.Scrollbar(parts_frame, orient="vertical", command=self.parts_tree.yview)
        self.parts_tree.configure(yscrollcommand=scrollbar.set)
        
        self.parts_tree.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        
        btn_frame = ttk.Frame(parts_frame)
        btn_frame.grid(row=1, column=0, columnspan=2, pady=(10, 0))
        
        ttk.Button(btn_frame, text="Удалить", command=self.delete_selected_part).pack(side='left', padx=(0, 5))
        ttk.Button(btn_frame, text="Изменить кол-во", command=self.change_quantity).pack(side='left')
        
        parts_frame.grid_rowconfigure(0, weight=1)
        parts_frame.grid_columnconfigure(0, weight=1)
    
    def create_visualization_panel(self, parent):
        """Панель визуализации"""
        viz_frame = ttk.LabelFrame(parent, text="Визуализация раскроя", padding=10)
        viz_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        
        self.figure, self.ax = plt.subplots(figsize=(7, 5.5), dpi=120)
        self.canvas = FigureCanvasTkAgg(self.figure, viz_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        self.canvas.get_tk_widget().bind('<Double-Button-1>', lambda e: self.open_fullscreen_view())
    
    def create_stats_panel(self, parent):
        """Панель статистики"""
        stats_frame = ttk.LabelFrame(parent, text="Статистика", padding=10)
        stats_frame.grid(row=0, column=1, sticky="nsew")
        
        self.stats_text = tk.Text(stats_frame, width=30, font=('Courier', 9), 
                                  wrap=tk.WORD, bg='#F5F5F5')
        self.stats_text.pack(fill='both', expand=True)
        
        self.stats_text.insert(1.0, "Выполните оптимизацию\nдля просмотра статистики")
        self.stats_text.config(state='disabled')
    
    def create_status_bar(self, parent):
        """Строка состояния"""
        self.status_var = tk.StringVar(value="Готов к работе")
        status_bar = ttk.Label(parent, textvariable=self.status_var, 
                               relief=tk.SUNKEN, anchor=tk.W, padding=5)
        status_bar.pack(fill='x', pady=(10, 0))
    
    def _normalize_parts_list(self):
        """Нормализация списка деталей"""
        normalized = []
        for part in self.parts_list:
            if 'base_id' not in part:
                if 'id' in part:
                    part['base_id'] = part['id']
                else:
                    part['base_id'] = f"Дет_{len(normalized)+1}"
            
            if 'quantity' not in part:
                part['quantity'] = 1
            
            normalized.append(part)
        
        self.parts_list = normalized
    
    def add_part(self):
        """Добавление детали"""
        try:
            width = float(self.part_width_var.get())
            height = float(self.part_height_var.get())
            qty = int(self.part_qty_var.get())
            part_id = self.part_id_var.get().strip()
            
            if width <= 0 or height <= 0 or qty <= 0:
                raise ValueError("Размеры и количество должны быть положительными")
            
            if not part_id:
                part_id = f"Дет_{len(self.parts_list)+1}"
            
            self._normalize_parts_list()
            
            existing = False
            for i, item in enumerate(self.parts_list):
                if item.get('base_id') == part_id and item.get('width') == width and item.get('height') == height:
                    self.parts_list[i]['quantity'] += qty
                    
                    for child in self.parts_tree.get_children():
                        if self.parts_tree.item(child)['values'][0] == part_id:
                            current_qty = int(self.parts_tree.item(child)['values'][3])
                            self.parts_tree.item(child, values=(part_id, width, height, current_qty + qty))
                            break
                    
                    existing = True
                    break
            
            if not existing:
                item = {
                    'base_id': part_id,
                    'width': width,
                    'height': height,
                    'quantity': qty
                }
                self.parts_list.append(item)
                self.parts_tree.insert('', 'end', values=(part_id, width, height, qty))
            
            self.status_var.set(f"Добавлено {qty} шт. детали {part_id} ({width}×{height} мм)")
            self.part_qty_var.set("1")
            
        except ValueError as e:
            messagebox.showerror("Ошибка", f"Некорректные данные: {e}")
    
    def clear_parts(self):
        """Очистка списка"""
        if messagebox.askyesno("Подтверждение", "Очистить список деталей?"):
            self.parts_list.clear()
            for item in self.parts_tree.get_children():
                self.parts_tree.delete(item)
            self.status_var.set("Список деталей очищен")
    
    def delete_selected_part(self):
        """Удаление выбранной детали"""
        selected = self.parts_tree.selection()
        if not selected:
            messagebox.showwarning("Предупреждение", "Выберите деталь для удаления")
            return
        
        for item in selected:
            values = self.parts_tree.item(item)['values']
            part_id = values[0]
            
            self._normalize_parts_list()
            self.parts_list = [p for p in self.parts_list if p.get('base_id') != part_id]
            self.parts_tree.delete(item)
        
        self.status_var.set(f"Удалено {len(selected)} типов деталей")
    
    def change_quantity(self):
        """Изменение количества"""
        selected = self.parts_tree.selection()
        if not selected:
            messagebox.showwarning("Предупреждение", "Выберите деталь")
            return
        
        item = selected[0]
        values = self.parts_tree.item(item)['values']
        current_qty = int(values[3])
        part_id = values[0]
        
        dialog = tk.Toplevel(self.root)
        dialog.title("Изменить количество")
        dialog.geometry("300x150")
        dialog.transient(self.root)
        dialog.grab_set()
        
        ttk.Label(dialog, text=f"Деталь: {part_id}", font=('Arial', 10)).pack(pady=10)
        ttk.Label(dialog, text="Новое количество:").pack()
        
        qty_var = tk.StringVar(value=str(current_qty))
        ttk.Entry(dialog, textvariable=qty_var, width=10).pack(pady=5)
        
        def apply():
            try:
                new_qty = int(qty_var.get())
                if new_qty < 0:
                    raise ValueError
                
                self._normalize_parts_list()
                
                for part in self.parts_list:
                    if part.get('base_id') == part_id:
                        part['quantity'] = new_qty
                        break
                
                self.parts_tree.item(item, values=(values[0], values[1], values[2], new_qty))
                dialog.destroy()
                self.status_var.set(f"Количество детали {part_id} изменено на {new_qty}")
                
            except ValueError:
                messagebox.showerror("Ошибка", "Введите целое неотрицательное число")
        
        ttk.Button(dialog, text="Применить", command=apply).pack(pady=10)
    
    def get_selected_algorithm(self):
        """Получение выбранного алгоритма"""
        algo_dict = {algo.value: algo for algo in CuttingAlgorithm}
        return algo_dict.get(self.algorithm_var.get(), CuttingAlgorithm.GUILLOTINE_BEST_FIT)
    
    def optimize(self):
        """Запуск оптимизации"""
        if not self.parts_list:
            messagebox.showwarning("Предупреждение", "Добавьте детали для раскроя")
            return
        
        try:
            sheet_width = float(self.sheet_width_var.get())
            sheet_height = float(self.sheet_height_var.get())
            saw_width = float(self.saw_width_var.get())
            
            if sheet_width <= 0 or sheet_height <= 0:
                raise ValueError("Размеры листа должны быть положительными")
            
            if saw_width < 0:
                raise ValueError("Толщина пилы не может быть отрицательной")
            
        except ValueError as e:
            messagebox.showerror("Ошибка", f"Некорректные параметры листа: {e}")
            return
        
        self._normalize_parts_list()
        selected_algo = self.get_selected_algorithm()
        
        self.current_optimizer = SheetCuttingOptimizer(sheet_width, sheet_height, saw_width)
        
        color_index = 0
        colors = [
            "#FFB3BA", "#BAFFC9", "#BAE1FF", "#FFFFBA", "#E8BAFF",
            "#FFD4BA", "#BAFFF5", "#F0BAFF", "#BAFFE0", "#FFE8BA",
            "#BADDEE", "#FFC9DE", "#C9FFE5", "#FFE4C4", "#D4BAFF"
        ]
        
        for part_data in self.parts_list:
            color = colors[color_index % len(colors)]
            for i in range(part_data['quantity']):
                part_id = f"{part_data['base_id']}_{i+1}"
                self.current_optimizer.add_part(
                    part_data['width'], part_data['height'], 1, part_id, color
                )
            color_index += 1
        
        self.status_var.set(f"Выполняется оптимизация: {selected_algo.value}...")
        self.root.update()
        
        start_time = time.time()
        placed_parts, strategy = self.current_optimizer.optimize(selected_algo)
        elapsed_time = time.time() - start_time
        
        self.current_strategy = strategy
        
        overlaps = self.current_optimizer.check_overlaps()
        if overlaps:
            messagebox.showwarning("Внимание", 
                f"Обнаружены перекрытия деталей: {len(overlaps)} случаев.\n"
                f"Первое перекрытие: {overlaps[0][0]} и {overlaps[0][1]}")
        
        self.update_visualization(placed_parts, strategy)
        self.update_statistics(placed_parts, elapsed_time)
        
        placed_count = len(placed_parts)
        total_count = sum(p.get('quantity', 1) for p in self.parts_list)
        
        self.status_var.set(f"Готово за {elapsed_time:.2f}с | {strategy} | "
                           f"Размещено {placed_count} из {total_count} деталей")
        self.current_result = placed_parts
    
    def open_fullscreen_view(self):
        """Открытие полноэкранного просмотра"""
        if not self.current_result or not self.current_optimizer:
            messagebox.showwarning("Предупреждение", "Сначала выполните оптимизацию")
            return
        
        FullScreenViewer(self.root, self.current_optimizer, 
                        self.current_result, self.current_strategy)
    
    def update_visualization(self, placed_parts, strategy=""):
        """Обновление визуализации"""
        self.ax.clear()
        
        if not self.current_optimizer:
            return
        
        sheet = plt.Rectangle((0, 0), 
                             self.current_optimizer.sheet_width,
                             self.current_optimizer.sheet_height,
                             linewidth=1.2, 
                             edgecolor='#333333', 
                             facecolor='#FAFAFA',
                             zorder=1)
        self.ax.add_patch(sheet)
        
        for part in placed_parts:
            rect = plt.Rectangle(
                (part['x'], part['y']),
                part['placed_width'],
                part['placed_height'],
                linewidth=0.6,
                edgecolor='#000000',
                facecolor=part.get('color', '#CCCCCC'),
                alpha=0.75,
                zorder=2
            )
            self.ax.add_patch(rect)
            
            min_dim = min(part['placed_width'], part['placed_height'])
            fontsize = max(4.5, min(7.5, min_dim / 70))
            
            base_id = part['id'].rsplit('_', 1)[0] if '_' in part['id'] else part['id']
            label = base_id
            if part.get('rotated'):
                label += '↻'
            
            self.ax.text(part['x'] + part['placed_width']/2, 
                        part['y'] + part['placed_height']/2,
                        label, 
                        ha='center', va='center', 
                        fontsize=fontsize,
                        fontweight='normal',
                        color='#000000',
                        zorder=3)
        
        if self.current_optimizer.saw_width > 0:
            for cut_type, pos, start, end in self.current_optimizer.cut_lines:
                if cut_type == 'vertical':
                    rect = plt.Rectangle(
                        (pos, start), 
                        self.current_optimizer.saw_width, 
                        end - start,
                        facecolor='#FF4444', 
                        alpha=0.25, 
                        linewidth=0,
                        zorder=1
                    )
                else:
                    rect = plt.Rectangle(
                        (start, pos), 
                        end - start, 
                        self.current_optimizer.saw_width,
                        facecolor='#FF4444', 
                        alpha=0.25, 
                        linewidth=0,
                        zorder=1
                    )
                self.ax.add_patch(rect)
        
        self.ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.3)
        
        margin = 40
        self.ax.set_xlim(-margin, self.current_optimizer.sheet_width + margin)
        self.ax.set_ylim(-margin, self.current_optimizer.sheet_height + margin)
        self.ax.set_aspect('equal')
        
        self.ax.set_xlabel('Ширина, мм', fontsize=8, color='#666666')
        self.ax.set_ylabel('Высота, мм', fontsize=8, color='#666666')
        self.ax.tick_params(axis='both', which='major', labelsize=6)
        
        total_area = self.current_optimizer.sheet_width * self.current_optimizer.sheet_height
        used_area = sum(p['placed_width'] * p['placed_height'] for p in placed_parts)
        utilization = used_area / total_area * 100 if total_area > 0 else 0
        
        title = f'{self.current_optimizer.sheet_width:.0f}×{self.current_optimizer.sheet_height:.0f} мм'
        if strategy:
            title += f' | {strategy}'
        title += f' | КИМ: {utilization:.1f}%'
        
        self.ax.set_title(title, fontsize=9, fontweight='normal', pad=10, color='#333333')
        
        self.figure.tight_layout(pad=2)
        self.canvas.draw()
    
    def update_statistics(self, placed_parts, elapsed_time=0):
        """Обновление статистики"""
        self.stats_text.config(state='normal')
        self.stats_text.delete(1.0, tk.END)
        
        if not self.current_optimizer:
            return
        
        self._normalize_parts_list()
        total_parts = sum(p.get('quantity', 1) for p in self.parts_list)
        placed_count = len(placed_parts)
        not_placed = total_parts - placed_count
        
        total_area = self.current_optimizer.sheet_width * self.current_optimizer.sheet_height
        used_area = sum(p['placed_width'] * p['placed_height'] for p in placed_parts)
        waste_area = total_area - used_area
        
        stats = f"СТАТИСТИКА\n{'═'*25}\n\n"
        stats += f"📏 Лист:\n"
        stats += f"   {self.current_optimizer.sheet_width:.0f}×{self.current_optimizer.sheet_height:.0f} мм\n\n"
        stats += f"🪚 Пила: {self.current_optimizer.saw_width:.1f} мм\n\n"
        stats += f"⚙️ Алгоритм:\n"
        stats += f"   {self.current_strategy}\n\n"
        stats += f"⏱️ Время: {elapsed_time:.2f} сек\n\n"
        stats += f"{'─'*25}\n\n"
        stats += f"📦 Всего: {total_parts}\n"
        stats += f"✅ Размещено: {placed_count}\n"
        stats += f"❌ Осталось: {not_placed}\n\n"
        stats += f"{'─'*25}\n\n"
        stats += f"📐 Площадь листа:\n"
        stats += f"   {total_area:,.0f} мм²\n\n"
        stats += f"📊 Использовано:\n"
        stats += f"   {used_area:,.0f} мм²\n\n"
        stats += f"🗑️ Отходы:\n"
        stats += f"   {waste_area:,.0f} мм²\n\n"
        stats += f"📈 КИМ: {used_area/total_area*100:.1f}%"
        
        self.stats_text.insert(1.0, stats)
        self.stats_text.config(state='disabled')
    
    def export_to_excel(self):
        """Экспорт в Excel"""
        if not self.current_result:
            messagebox.showwarning("Предупреждение", "Сначала выполните оптимизацию")
            return
        
        try:
            import openpyxl
            from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
            from openpyxl.utils import get_column_letter
        except ImportError:
            messagebox.showerror("Ошибка", "Установите openpyxl: pip install openpyxl")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        
        if not filename:
            return
        
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "План раскроя"
        
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=11)
        border = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'), bottom=Side(style='thin')
        )
        
        headers = ['№', 'Деталь', 'Ширина (мм)', 'Высота (мм)', 'X (мм)', 'Y (мм)', 
                   'Повернута', 'Площадь (мм²)']
        
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center')
            cell.border = border
        
        for row, part in enumerate(self.current_result, 2):
            base_id = part['id'].rsplit('_', 1)[0] if '_' in part['id'] else part['id']
            
            ws.cell(row=row, column=1, value=row-1).border = border
            ws.cell(row=row, column=2, value=base_id).border = border
            ws.cell(row=row, column=3, value=part['placed_width']).border = border
            ws.cell(row=row, column=4, value=part['placed_height']).border = border
            ws.cell(row=row, column=5, value=round(part['x'], 1)).border = border
            ws.cell(row=row, column=6, value=round(part['y'], 1)).border = border
            ws.cell(row=row, column=7, value="Да" if part.get('rotated') else "Нет").border = border
            
            area = part['placed_width'] * part['placed_height']
            ws.cell(row=row, column=8, value=area).border = border
            
            if part.get('color'):
                color_hex = part['color'].replace('#', '')
                fill = PatternFill(start_color=color_hex, end_color=color_hex, fill_type="solid")
                ws.cell(row=row, column=2).fill = fill
        
        for col in range(1, len(headers) + 1):
            max_length = 0
            column_letter = get_column_letter(col)
            for row in range(1, len(self.current_result) + 2):
                cell = ws.cell(row=row, column=col)
                if cell.value:
                    max_length = max(max_length, len(str(cell.value)))
            ws.column_dimensions[column_letter].width = min(max_length + 2, 25)
        
        wb.save(filename)
        messagebox.showinfo("Успех", f"Данные экспортированы в {filename}")
        self.status_var.set(f"Экспортировано в {filename}")
    
    def save_project(self):
        """Сохранение проекта"""
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if not filename:
            return
        
        self._normalize_parts_list()
        
        project_data = {
            'sheet_width': float(self.sheet_width_var.get()),
            'sheet_height': float(self.sheet_height_var.get()),
            'saw_width': float(self.saw_width_var.get()),
            'algorithm': self.algorithm_var.get(),
            'parts': self.parts_list
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(project_data, f, ensure_ascii=False, indent=2)
        
        messagebox.showinfo("Успех", f"Проект сохранен в {filename}")
        self.status_var.set(f"Проект сохранен")
    
    def load_project(self):
        """Загрузка проекта"""
        filename = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if not filename:
            return
        
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                project_data = json.load(f)
            
            self.sheet_width_var.set(str(project_data['sheet_width']))
            self.sheet_height_var.set(str(project_data['sheet_height']))
            self.saw_width_var.set(str(project_data['saw_width']))
            
            if 'algorithm' in project_data:
                self.algorithm_var.set(project_data['algorithm'])
            
            self.parts_list.clear()
            for item in self.parts_tree.get_children():
                self.parts_tree.delete(item)
            
            self.parts_list = project_data['parts']
            self._normalize_parts_list()
            
            for part in self.parts_list:
                self.parts_tree.insert('', 'end', 
                    values=(part.get('base_id', '?'), 
                           part.get('width', 0), 
                           part.get('height', 0), 
                           part.get('quantity', 1)))
            
            self.status_var.set(f"Проект загружен из {filename}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить проект: {str(e)}")
    
    def add_test_data(self):
        """Добавление тестовых данных"""
        self.parts_list.clear()
        for item in self.parts_tree.get_children():
            self.parts_tree.delete(item)
        
        test_parts = [
            ('A', 600, 400, 5),
            ('B', 400, 300, 8),
            ('C', 800, 500, 3),
            ('D', 350, 250, 6),
            ('E', 500, 350, 4),
        ]
        
        for part_id, width, height, qty in test_parts:
            self.parts_list.append({
                'base_id': part_id,
                'width': width,
                'height': height,
                'quantity': qty
            })
            self.parts_tree.insert('', 'end', values=(part_id, width, height, qty))

def main():
    root = tk.Tk()
    
    style = ttk.Style()
    style.theme_use('clam')
    
    app = CuttingApp(root)
    
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    root.mainloop()

if __name__ == "__main__":
    main()
