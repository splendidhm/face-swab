#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
얼굴 합성 프로그램 GUI 버전 (Face Swap GUI)
비디오에 얼굴을 자연스럽게 합성하는 GUI 프로그램

기능:
- 사용자 친화적인 GUI 인터페이스
- 원본 영상, 얼굴 이미지, 처리된 영상 미리보기
- 실시간 진행률 표시
- 드래그 앤 드롭 지원
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
import threading
import os
import sys
import time
from PIL import Image, ImageTk
import logging
from typing import Tuple, List, Optional
from pathlib import Path

# 기존 FaceSwapper 클래스 import
import importlib.util
import sys

# face_swab.py 모듈을 동적으로 로드
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
face_swab_path = os.path.join(current_dir, "face swab.py")

if not os.path.exists(face_swab_path):
    raise FileNotFoundError(f"face swab.py 파일을 찾을 수 없습니다: {face_swab_path}")

spec = importlib.util.spec_from_file_location("face_swab", face_swab_path)
face_swab_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(face_swab_module)
FaceSwapper = face_swab_module.FaceSwapper

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

class FaceSwapGUI:
    """얼굴 합성 GUI 클래스"""
    
    def __init__(self, root):
        """GUI 초기화"""
        self.root = root
        self.root.title("얼굴 합성 프로그램 - KG F&B")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # 창을 화면 중앙에 배치
        self.center_window()
        
        # 창을 최상위로 가져오기
        self.root.lift()
        self.root.attributes('-topmost', True)
        self.root.after_idle(lambda: self.root.attributes('-topmost', False))
        
        # 창 포커스
        self.root.focus_force()
        
        # 키보드 단축키 설정
        self.setup_keyboard_shortcuts()
        
        # 메뉴바 설정
        self.setup_menu()
        
        # 변수 초기화
        self.video_path = tk.StringVar()
        self.face_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.blend_ratio = tk.DoubleVar(value=0.7)
        self.is_processing = False
        
        # FaceSwapper 인스턴스
        self.face_swapper = None
        self.face_swapper_initialized = False
        self.face_swapper_init_error = None
        
        # 미리보기 이미지들
        self.video_preview = None
        self.face_preview = None
        self.result_preview = None
        
        # GUI 구성
        self.setup_gui()
        
        # 드래그 앤 드롭 설정
        self.setup_drag_drop()
        
        # FaceSwapper 초기화 (백그라운드에서)
        self.init_face_swapper()
    
    def center_window(self):
        """창을 화면 중앙에 배치"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')
    
    def setup_gui(self):
        """GUI 레이아웃 설정"""
        # 메인 프레임
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 제목
        title_label = ttk.Label(main_frame, text="🎭 얼굴 합성 프로그램", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # 파일 선택 섹션
        self.setup_file_selection(main_frame)
        
        # 미리보기 섹션
        self.setup_preview_section(main_frame)
        
        # 설정 및 제어 섹션
        self.setup_control_section(main_frame)
        
        # 진행률 표시
        self.setup_progress_section(main_frame)
        
        # 상태 표시
        self.setup_status_section(main_frame)
        
        # 그리드 가중치 설정
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
    
    def setup_file_selection(self, parent):
        """파일 선택 섹션 설정"""
        # 파일 선택 프레임
        file_frame = ttk.LabelFrame(parent, text="📁 파일 선택", padding="10")
        file_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 원본 영상 선택
        ttk.Label(file_frame, text="원본 영상:").grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Entry(file_frame, textvariable=self.video_path, width=50).grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))
        ttk.Button(file_frame, text="찾아보기", command=self.select_video).grid(row=0, column=2)
        
        # 얼굴 이미지 선택
        ttk.Label(file_frame, text="얼굴 이미지:").grid(row=1, column=0, sticky=tk.W, padx=(0, 10), pady=(5, 0))
        ttk.Entry(file_frame, textvariable=self.face_path, width=50).grid(row=1, column=1, sticky=(tk.W, tk.E), padx=(0, 10), pady=(5, 0))
        ttk.Button(file_frame, text="찾아보기", command=self.select_face).grid(row=1, column=2, pady=(5, 0))
        
        # 출력 파일 선택
        ttk.Label(file_frame, text="출력 파일:").grid(row=2, column=0, sticky=tk.W, padx=(0, 10), pady=(5, 0))
        ttk.Entry(file_frame, textvariable=self.output_path, width=50).grid(row=2, column=1, sticky=(tk.W, tk.E), padx=(0, 10), pady=(5, 0))
        ttk.Button(file_frame, text="찾아보기", command=self.select_output).grid(row=2, column=2, pady=(5, 0))
        
        file_frame.columnconfigure(1, weight=1)
    
    def setup_preview_section(self, parent):
        """미리보기 섹션 설정"""
        # 미리보기 프레임
        preview_frame = ttk.LabelFrame(parent, text="👁️ 미리보기", padding="10")
        preview_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # 3개 컬럼으로 나누기
        # 원본 영상 미리보기
        video_frame = ttk.Frame(preview_frame)
        video_frame.grid(row=0, column=0, padx=(0, 10), sticky=(tk.W, tk.E, tk.N, tk.S))
        
        ttk.Label(video_frame, text="원본 영상", font=('Arial', 12, 'bold')).pack(pady=(0, 5))
        self.video_label = tk.Label(video_frame, text="영상을 선택하세요", 
                                   background='white', relief='sunken', width=25, height=10)
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # 얼굴 이미지 미리보기
        face_frame = ttk.Frame(preview_frame)
        face_frame.grid(row=0, column=1, padx=5, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        ttk.Label(face_frame, text="얼굴 이미지", font=('Arial', 12, 'bold')).pack(pady=(0, 5))
        self.face_label = tk.Label(face_frame, text="얼굴 이미지를 선택하세요", 
                                  background='white', relief='sunken', width=25, height=10)
        self.face_label.pack(fill=tk.BOTH, expand=True)
        
        # 처리된 영상 미리보기
        result_frame = ttk.Frame(preview_frame)
        result_frame.grid(row=0, column=2, padx=(10, 0), sticky=(tk.W, tk.E, tk.N, tk.S))
        
        ttk.Label(result_frame, text="처리된 영상", font=('Arial', 12, 'bold')).pack(pady=(0, 5))
        self.result_label = tk.Label(result_frame, text="처리 후 결과가 표시됩니다", 
                                    background='white', relief='sunken', width=25, height=10)
        self.result_label.pack(fill=tk.BOTH, expand=True)
        
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.columnconfigure(1, weight=1)
        preview_frame.columnconfigure(2, weight=1)
        preview_frame.rowconfigure(0, weight=1)
    
    def setup_control_section(self, parent):
        """설정 및 제어 섹션 설정"""
        # 제어 프레임
        control_frame = ttk.LabelFrame(parent, text="⚙️ 설정 및 제어", padding="10")
        control_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 블렌딩 비율 설정
        blend_frame = ttk.Frame(control_frame)
        blend_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 20))
        
        ttk.Label(blend_frame, text="블렌딩 비율:").pack(side=tk.LEFT, padx=(0, 10))
        self.blend_scale = ttk.Scale(blend_frame, from_=0.0, to=1.0, 
                                   variable=self.blend_ratio, orient=tk.HORIZONTAL, length=200)
        self.blend_scale.pack(side=tk.LEFT, padx=(0, 10))
        
        self.blend_value_label = ttk.Label(blend_frame, text="0.7")
        self.blend_value_label.pack(side=tk.LEFT)
        
        # 블렌딩 비율 값 업데이트
        self.blend_scale.configure(command=self.update_blend_value)
        
        # 버튼들
        button_frame = ttk.Frame(control_frame)
        button_frame.grid(row=0, column=1, sticky=tk.E)
        
        self.process_button = ttk.Button(button_frame, text="🎬 처리 시작", 
                                       command=self.start_processing, style='Accent.TButton', state='disabled')
        self.process_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.stop_button = ttk.Button(button_frame, text="⏹️ 중지", 
                                    command=self.stop_processing, state='disabled')
        self.stop_button.pack(side=tk.LEFT)
        
        # 재초기화 버튼 추가
        self.retry_button = ttk.Button(button_frame, text="🔄 재초기화", 
                                     command=self.retry_init_face_swapper, state='disabled')
        self.retry_button.pack(side=tk.LEFT, padx=(10, 0))
        
        control_frame.columnconfigure(0, weight=1)
    
    def setup_progress_section(self, parent):
        """진행률 표시 섹션 설정"""
        # 진행률 프레임
        progress_frame = ttk.LabelFrame(parent, text="📊 진행률", padding="10")
        progress_frame.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 진행률 바
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, 
                                          maximum=100, length=400, mode='determinate')
        self.progress_bar.pack(fill=tk.X, pady=(0, 5))
        
        # 진행률 텍스트와 시간 정보
        progress_info_frame = ttk.Frame(progress_frame)
        progress_info_frame.pack(fill=tk.X)
        
        self.progress_label = ttk.Label(progress_info_frame, text="대기 중...")
        self.progress_label.pack(side=tk.LEFT)
        
        self.time_label = ttk.Label(progress_info_frame, text="")
        self.time_label.pack(side=tk.RIGHT)
        
        # 처리 시간 추적
        self.start_time = None
        self.current_frame = 0
        self.total_frames = 0
    
    def setup_drag_drop(self):
        """드래그 앤 드롭 설정"""
        try:
            # tkinterdnd2 라이브러리 사용 (선택사항)
            from tkinterdnd2 import DND_FILES, TkinterDnD
            
            # 드래그 앤 드롭 이벤트 바인딩
            self.video_label.drop_target_register(DND_FILES)
            self.video_label.dnd_bind('<<Drop>>', self.on_video_drop)
            
            self.face_label.drop_target_register(DND_FILES)
            self.face_label.dnd_bind('<<Drop>>', self.on_face_drop)
            
        except ImportError:
            # tkinterdnd2가 없는 경우 기본 기능만 사용
            pass
    
    def on_video_drop(self, event):
        """비디오 파일 드롭 처리"""
        files = self.root.tk.splitlist(event.data)
        if files:
            video_file = files[0]
            if video_file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                self.video_path.set(video_file)
                self.load_video_preview(video_file)
            else:
                messagebox.showerror("오류", "지원되지 않는 비디오 형식입니다.")
    
    def on_face_drop(self, event):
        """얼굴 이미지 파일 드롭 처리"""
        files = self.root.tk.splitlist(event.data)
        if files:
            image_file = files[0]
            if image_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                self.face_path.set(image_file)
                self.load_face_preview(image_file)
            else:
                messagebox.showerror("오류", "지원되지 않는 이미지 형식입니다.")
    
    def setup_keyboard_shortcuts(self):
        """키보드 단축키 설정"""
        # Ctrl+O: 비디오 파일 열기
        self.root.bind('<Control-o>', lambda e: self.browse_video())
        
        # Ctrl+I: 이미지 파일 열기
        self.root.bind('<Control-i>', lambda e: self.browse_face())
        
        # F5: 처리 시작
        self.root.bind('<F5>', lambda e: self.start_processing() if not self.is_processing else None)
        
        # Escape: 처리 중지
        self.root.bind('<Escape>', lambda e: self.stop_processing() if self.is_processing else None)
        
        # Ctrl+Q: 프로그램 종료
        self.root.bind('<Control-q>', lambda e: self.root.quit())
    
    def setup_menu(self):
        """메뉴바 설정"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # 파일 메뉴
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="파일", menu=file_menu)
        file_menu.add_command(label="비디오 열기 (Ctrl+O)", command=self.browse_video)
        file_menu.add_command(label="이미지 열기 (Ctrl+I)", command=self.browse_face)
        file_menu.add_separator()
        file_menu.add_command(label="종료 (Ctrl+Q)", command=self.root.quit)
        
        # 편집 메뉴
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="편집", menu=edit_menu)
        edit_menu.add_command(label="처리 시작 (F5)", command=lambda: self.start_processing() if not self.is_processing else None)
        edit_menu.add_command(label="처리 중지 (Esc)", command=lambda: self.stop_processing() if self.is_processing else None)
        edit_menu.add_separator()
        edit_menu.add_command(label="FaceSwapper 재초기화", command=self.retry_init_face_swapper)
        
        # 도움말 메뉴
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="도움말", menu=help_menu)
        help_menu.add_command(label="사용법", command=self.show_help)
        help_menu.add_command(label="키보드 단축키", command=self.show_shortcuts)
        help_menu.add_separator()
        help_menu.add_command(label="정보", command=self.show_about)
    
    def show_help(self):
        """도움말 표시"""
        help_text = """
얼굴 합성 프로그램 사용법

1. 원본 영상 선택
   - '원본 영상 찾아보기' 버튼 클릭
   - 또는 Ctrl+O 키 사용
   - 지원 형식: MP4, AVI, MOV, MKV

2. 얼굴 이미지 선택
   - '얼굴 이미지 찾아보기' 버튼 클릭
   - 또는 Ctrl+I 키 사용
   - 지원 형식: JPG, PNG, BMP

3. 출력 파일 설정
   - 자동으로 설정되거나 수동으로 변경 가능

4. 블렌딩 비율 조정
   - 슬라이더로 0.0~1.0 사이 값 조정
   - 0.7이 권장값

5. 처리 시작
   - '처리 시작' 버튼 클릭
   - 또는 F5 키 사용

6. 문제 해결
   - FaceSwapper 초기화 실패 시 '재초기화' 버튼 클릭
   - 또는 편집 메뉴에서 'FaceSwapper 재초기화' 선택
        """
        messagebox.showinfo("사용법", help_text)
    
    def show_shortcuts(self):
        """키보드 단축키 표시"""
        shortcuts_text = """
키보드 단축키

Ctrl+O    : 비디오 파일 열기
Ctrl+I    : 이미지 파일 열기
F5        : 처리 시작
Escape    : 처리 중지
Ctrl+Q    : 프로그램 종료
        """
        messagebox.showinfo("키보드 단축키", shortcuts_text)
    
    def show_about(self):
        """프로그램 정보 표시"""
        about_text = """
얼굴 합성 프로그램 v1.0
KG F&B

OpenCV 기반 얼굴 합성 기술을 사용하여
비디오에 얼굴을 자연스럽게 합성합니다.

개발: AI Assistant
라이브러리: OpenCV, Tkinter, PIL
        """
        messagebox.showinfo("정보", about_text)
    
    def setup_status_section(self, parent):
        """상태 표시 섹션 설정"""
        # 상태 프레임
        status_frame = ttk.Frame(parent)
        status_frame.grid(row=5, column=0, columnspan=3, sticky=(tk.W, tk.E))
        
        # 상태 텍스트
        self.status_label = ttk.Label(status_frame, text="준비 완료", 
                                    font=('Arial', 10), foreground='green')
        self.status_label.pack(side=tk.LEFT)
        
        # 로그 버튼
        ttk.Button(status_frame, text="📋 로그 보기", 
                  command=self.show_log).pack(side=tk.RIGHT)
    
    def init_face_swapper(self):
        """FaceSwapper 초기화 (백그라운드에서)"""
        def init_worker():
            try:
                self.root.after(0, lambda: self.update_status("FaceSwapper 초기화 중...", 'blue'))
                self.face_swapper = FaceSwapper()
                self.face_swapper_initialized = True
                self.face_swapper_init_error = None
                self.root.after(0, lambda: self.update_status("FaceSwapper 초기화 완료", 'green'))
                self.root.after(0, lambda: self.update_process_button_state())
            except Exception as e:
                self.face_swapper_initialized = False
                self.face_swapper_init_error = str(e)
                self.root.after(0, lambda: self.update_status(f"초기화 실패: {str(e)}", 'red'))
                self.root.after(0, lambda: self.update_process_button_state())
        
        threading.Thread(target=init_worker, daemon=True).start()
    
    def update_process_button_state(self):
        """처리 버튼 상태 업데이트"""
        if self.face_swapper_initialized:
            self.process_button.configure(state='normal')
            self.retry_button.configure(state='disabled')
        else:
            self.process_button.configure(state='disabled')
            if self.face_swapper_init_error:
                self.retry_button.configure(state='normal')
            else:
                self.retry_button.configure(state='disabled')
    
    def retry_init_face_swapper(self):
        """FaceSwapper 재초기화"""
        self.face_swapper = None
        self.face_swapper_initialized = False
        self.face_swapper_init_error = None
        self.retry_button.configure(state='disabled')
        self.init_face_swapper()
    
    def select_video(self):
        """원본 영상 선택"""
        file_path = filedialog.askopenfilename(
            title="원본 영상 선택",
            filetypes=[
                ("비디오 파일", "*.mp4 *.avi *.mov *.mkv"),
                ("모든 파일", "*.*")
            ]
        )
        if file_path:
            self.video_path.set(file_path)
            self.load_video_preview(file_path)
            self.auto_set_output_path(file_path)
    
    def select_face(self):
        """얼굴 이미지 선택"""
        file_path = filedialog.askopenfilename(
            title="얼굴 이미지 선택",
            filetypes=[
                ("이미지 파일", "*.jpg *.jpeg *.png *.bmp"),
                ("모든 파일", "*.*")
            ]
        )
        if file_path:
            self.face_path.set(file_path)
            self.load_face_preview(file_path)
    
    def select_output(self):
        """출력 파일 선택"""
        file_path = filedialog.asksaveasfilename(
            title="출력 파일 저장",
            defaultextension=".mp4",
            filetypes=[
                ("MP4 파일", "*.mp4"),
                ("모든 파일", "*.*")
            ]
        )
        if file_path:
            self.output_path.set(file_path)
    
    def auto_set_output_path(self, video_path):
        """출력 파일 경로 자동 설정"""
        if not self.output_path.get():
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_dir = os.path.dirname(video_path)
            output_path = os.path.join(output_dir, f"{base_name}_face_swapped.mp4")
            self.output_path.set(output_path)
    
    def load_video_preview(self, video_path):
        """비디오 미리보기 로드"""
        try:
            cap = cv2.VideoCapture(video_path)
            ret, frame = cap.read()
            if ret:
                # 프레임 크기 조정
                frame = cv2.resize(frame, (300, 200))
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # PIL 이미지로 변환
                pil_image = Image.fromarray(frame_rgb)
                self.video_preview = ImageTk.PhotoImage(pil_image)
                
                # 라벨에 이미지 설정
                self.video_label.configure(image=self.video_preview, text="")
            else:
                self.video_label.configure(image="", text="비디오 로드 실패")
            cap.release()
        except Exception as e:
            self.video_label.configure(image="", text=f"오류: {str(e)}")
    
    def load_face_preview(self, face_path):
        """얼굴 이미지 미리보기 로드"""
        try:
            # 이미지 로드
            image = Image.open(face_path)
            
            # 크기 조정 (비율 유지)
            image.thumbnail((300, 200), Image.Resampling.LANCZOS)
            
            # PhotoImage로 변환
            self.face_preview = ImageTk.PhotoImage(image)
            
            # 라벨에 이미지 설정
            self.face_label.configure(image=self.face_preview, text="")
        except Exception as e:
            self.face_label.configure(image="", text=f"오류: {str(e)}")
    
    def update_blend_value(self, value):
        """블렌딩 비율 값 업데이트"""
        self.blend_value_label.configure(text=f"{float(value):.2f}")
    
    def update_progress(self, current_frame, total_frames, message=""):
        """진행률 업데이트"""
        if total_frames > 0:
            progress = (current_frame / total_frames) * 100
            self.progress_var.set(progress)
            
            # 시간 정보 업데이트
            if self.start_time is None:
                self.start_time = time.time()
                self.total_frames = total_frames
            
            elapsed_time = time.time() - self.start_time
            if current_frame > 0:
                estimated_total = elapsed_time * total_frames / current_frame
                remaining_time = estimated_total - elapsed_time
                
                elapsed_str = f"{int(elapsed_time//60):02d}:{int(elapsed_time%60):02d}"
                remaining_str = f"{int(remaining_time//60):02d}:{int(remaining_time%60):02d}"
                self.time_label.configure(text=f"경과: {elapsed_str} | 남은 시간: {remaining_str}")
            
            # 진행률 텍스트 업데이트
            if message:
                self.progress_label.configure(text=f"{message} ({current_frame}/{total_frames})")
            else:
                self.progress_label.configure(text=f"처리 중... ({current_frame}/{total_frames})")
    
    def start_processing(self):
        """처리 시작"""
        # 입력 검증
        if not self.video_path.get():
            messagebox.showerror("오류", "원본 영상을 선택해주세요.")
            return
        
        if not self.face_path.get():
            messagebox.showerror("오류", "얼굴 이미지를 선택해주세요.")
            return
        
        if not self.output_path.get():
            messagebox.showerror("오류", "출력 파일 경로를 설정해주세요.")
            return
        
        if not self.face_swapper_initialized:
            if self.face_swapper_init_error:
                messagebox.showerror("오류", f"FaceSwapper 초기화에 실패했습니다:\n{self.face_swapper_init_error}\n\n'재초기화' 버튼을 클릭하여 다시 시도해주세요.")
            else:
                messagebox.showwarning("대기", "FaceSwapper가 아직 초기화되지 않았습니다. 잠시 후 다시 시도해주세요.")
            return
        
        # UI 상태 변경
        self.is_processing = True
        self.process_button.configure(state='disabled')
        self.stop_button.configure(state='normal')
        self.progress_var.set(0)
        self.progress_label.configure(text="처리 중...")
        self.time_label.configure(text="")
        self.start_time = None  # 시간 초기화
        self.update_status("처리 시작", 'blue')
        
        # 백그라운드에서 처리 실행
        threading.Thread(target=self.process_video, daemon=True).start()
    
    def stop_processing(self):
        """처리 중지"""
        self.is_processing = False
        self.update_status("처리 중지됨", 'orange')
        self.progress_label.configure(text="중지됨")
    
    def process_video(self):
        """비디오 처리 (백그라운드)"""
        try:
            # 처리 시작
            self.root.after(0, lambda: self.update_status("비디오 처리 중...", 'blue'))
            
            # FaceSwapper로 처리 (진행률 콜백 포함)
            processed_frames = self.face_swapper.process_video(
                self.video_path.get(),
                self.face_path.get(),
                self.output_path.get(),
                self.blend_ratio.get(),
                progress_callback=lambda frame, total, msg: self.root.after(0, lambda: self.update_progress(frame, total, msg))
            )
            
            if self.is_processing:
                # 성공적으로 완료
                self.root.after(0, lambda: self.update_status("처리 완료!", 'green'))
                self.root.after(0, lambda: self.progress_label.configure(text="완료"))
                self.root.after(0, lambda: self.progress_var.set(100))
                self.root.after(0, lambda: self.load_result_preview())
                self.root.after(0, lambda: messagebox.showinfo("완료", 
                    f"처리가 완료되었습니다!\n처리된 프레임: {processed_frames}\n출력 파일: {self.output_path.get()}"))
            else:
                self.root.after(0, lambda: self.update_status("처리 중지됨", 'orange'))
                
        except Exception as e:
            if self.is_processing:
                self.root.after(0, lambda: self.update_status(f"오류: {str(e)}", 'red'))
                self.root.after(0, lambda: messagebox.showerror("오류", f"처리 중 오류가 발생했습니다:\n{str(e)}"))
        
        finally:
            # UI 상태 복원
            self.root.after(0, lambda: self.reset_ui_state())
    
    def load_result_preview(self):
        """결과 비디오 미리보기 로드"""
        try:
            if os.path.exists(self.output_path.get()):
                cap = cv2.VideoCapture(self.output_path.get())
                ret, frame = cap.read()
                if ret:
                    # 프레임 크기 조정
                    frame = cv2.resize(frame, (300, 200))
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # PIL 이미지로 변환
                    pil_image = Image.fromarray(frame_rgb)
                    self.result_preview = ImageTk.PhotoImage(pil_image)
                    
                    # 라벨에 이미지 설정
                    self.result_label.configure(image=self.result_preview, text="")
                else:
                    self.result_label.configure(image="", text="결과 로드 실패")
                cap.release()
        except Exception as e:
            self.result_label.configure(image="", text=f"오류: {str(e)}")
    
    def reset_ui_state(self):
        """UI 상태 복원"""
        self.is_processing = False
        self.process_button.configure(state='normal')
        self.stop_button.configure(state='disabled')
    
    def update_status(self, message, color='black'):
        """상태 메시지 업데이트"""
        self.status_label.configure(text=message, foreground=color)
    
    def browse_video(self):
        """비디오 파일 선택"""
        file_path = filedialog.askopenfilename(
            title="원본 영상 선택",
            filetypes=[
                ("비디오 파일", "*.mp4 *.avi *.mov *.mkv"),
                ("모든 파일", "*.*")
            ]
        )
        if file_path:
            self.video_path.set(file_path)
            self.load_video_preview(file_path)
            # 출력 파일 자동 설정
            base_name = os.path.splitext(file_path)[0]
            output_path = f"{base_name}_face_swapped.mp4"
            self.output_path.set(output_path)
    
    def browse_face(self):
        """얼굴 이미지 파일 선택"""
        file_path = filedialog.askopenfilename(
            title="얼굴 이미지 선택",
            filetypes=[
                ("이미지 파일", "*.jpg *.jpeg *.png *.bmp"),
                ("모든 파일", "*.*")
            ]
        )
        if file_path:
            self.face_path.set(file_path)
            self.load_face_preview(file_path)
    
    def show_log(self):
        """로그 창 표시"""
        log_window = tk.Toplevel(self.root)
        log_window.title("처리 로그")
        log_window.geometry("600x400")
        
        # 텍스트 위젯
        text_widget = tk.Text(log_window, wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(log_window, orient=tk.VERTICAL, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        # 로그 파일 읽기
        try:
            if os.path.exists('face_swap.log'):
                with open('face_swap.log', 'r', encoding='utf-8') as f:
                    log_content = f.read()
                text_widget.insert(tk.END, log_content)
            else:
                text_widget.insert(tk.END, "로그 파일이 없습니다.")
        except Exception as e:
            text_widget.insert(tk.END, f"로그 파일 읽기 오류: {str(e)}")
        
        # 레이아웃
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

def main():
    """메인 함수"""
    try:
        root = tk.Tk()
        
        # 스타일 설정
        style = ttk.Style()
        style.theme_use('clam')
        
        # 앱 실행
        app = FaceSwapGUI(root)
        
        # 창 닫기 이벤트 처리
        def on_closing():
            if app.is_processing:
                if messagebox.askokcancel("종료", "처리가 진행 중입니다. 정말 종료하시겠습니까?"):
                    app.is_processing = False
                    root.destroy()
            else:
                root.destroy()
        
        root.protocol("WM_DELETE_WINDOW", on_closing)
        
        # 창 표시 확인
        print("GUI 창이 열렸습니다. 창이 보이지 않으면 Alt+Tab을 눌러 확인해보세요.")
        
        # GUI 실행
        root.mainloop()
        
    except Exception as e:
        print(f"GUI 실행 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
