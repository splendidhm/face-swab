#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
얼굴 합성 프로그램 (Face Swap)
KG F&B - 비디오에 얼굴을 자연스럽게 합성하는 프로그램

기능:
- 사용자 얼굴 이미지를 비디오에 합성
- 얼굴의 표정과 움직임을 영상에 맞게 자연스럽게 조정
- 최종 결과물을 MP4로 저장

사용법:
python face_swab.py --video input.mp4 --face face.jpg --output result.mp4
"""

import cv2
import numpy as np
import argparse
import logging
import os
import sys
from typing import Tuple, List, Optional
from pathlib import Path

# 로깅 설정
def setup_logging():
    """로깅 설정 초기화"""
    try:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler('face_swap.log', encoding='utf-8')
            ]
        )
    except Exception as e:
        # 로그 파일 생성 실패 시 콘솔만 사용
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler(sys.stdout)]
        )
        print(f"로그 파일 생성 실패, 콘솔만 사용: {e}")

setup_logging()
logger = logging.getLogger(__name__)

def imread_unicode(filename):
    """
    한글 경로가 포함된 이미지 파일을 읽는 함수
    OpenCV의 cv2.imread는 한글 경로를 지원하지 않으므로 numpy를 사용
    """
    try:
        # numpy를 사용하여 바이너리로 읽기
        stream = open(filename, "rb")
        bytes_data = bytearray(stream.read())
        numpyarray = np.asarray(bytes_data, dtype=np.uint8)
        
        # OpenCV로 디코딩
        img = cv2.imdecode(numpyarray, cv2.IMREAD_COLOR)
        stream.close()
        
        return img
    except Exception as e:
        logger.error(f"이미지 로드 실패: {filename}, 오류: {e}")
        return None

def create_videocapture_unicode(filename):
    """
    한글 경로가 포함된 비디오 파일을 읽는 함수
    OpenCV의 cv2.VideoCapture는 한글 경로를 지원하지 않으므로 임시 파일을 사용
    """
    try:
        # 먼저 일반적인 방법으로 시도
        cap = cv2.VideoCapture(filename)
        if cap.isOpened():
            return cap
        
        # 한글 경로인 경우 임시 파일로 복사
        import shutil
        import tempfile
        
        # 임시 파일 생성
        temp_dir = tempfile.gettempdir()
        temp_filename = os.path.join(temp_dir, f"temp_video_{os.getpid()}.mp4")
        
        # 원본 파일을 임시 파일로 복사
        shutil.copy2(filename, temp_filename)
        
        # 임시 파일로 VideoCapture 생성
        cap = cv2.VideoCapture(temp_filename)
        
        # 임시 파일 정리를 위한 속성 추가
        cap._temp_filename = temp_filename
        
        return cap
        
    except Exception as e:
        logger.error(f"비디오 로드 실패: {filename}, 오류: {e}")
        return None

class FaceSwapper:
    """얼굴 합성을 위한 메인 클래스"""
    
    def __init__(self):
        """얼굴 합성기 초기화"""
        logger.info("얼굴 합성기 초기화 중...")
        
        try:
            # OpenCV 얼굴 감지기 로드 (로컬 파일 우선)
            current_dir = os.path.dirname(os.path.abspath(__file__))
            face_cascade_paths = [
                os.path.join(current_dir, 'haarcascade_frontalface_default.xml'),  # 로컬 파일 우선
                'haarcascade_frontalface_default.xml',  # 현재 작업 디렉토리
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
                os.path.join(os.path.dirname(cv2.__file__), 'data', 'haarcascade_frontalface_default.xml')
            ]
            
            self.face_cascade = None
            for path in face_cascade_paths:
                try:
                    if os.path.exists(path):
                        self.face_cascade = cv2.CascadeClassifier(path)
                        if not self.face_cascade.empty():
                            logger.info(f"얼굴 감지기 로드 성공: {path}")
                            break
                        else:
                            logger.warning(f"얼굴 감지기 로드 실패 (빈 분류기): {path}")
                    else:
                        logger.debug(f"파일이 존재하지 않음: {path}")
                except Exception as e:
                    logger.debug(f"얼굴 감지기 로드 시도 실패: {path}, 오류: {e}")
                    continue
            
            if self.face_cascade is None or self.face_cascade.empty():
                raise ValueError(f"얼굴 감지기 로드 실패. 시도한 경로: {face_cascade_paths}")
            
            # 얼굴 특징점 감지기 (로컬 파일 우선)
            eye_cascade_paths = [
                os.path.join(current_dir, 'haarcascade_eye.xml'),  # 로컬 파일 우선
                'haarcascade_eye.xml',  # 현재 작업 디렉토리
                cv2.data.haarcascades + 'haarcascade_eye.xml',
                os.path.join(os.path.dirname(cv2.__file__), 'data', 'haarcascade_eye.xml')
            ]
            
            self.eye_cascade = None
            for path in eye_cascade_paths:
                try:
                    if os.path.exists(path):
                        self.eye_cascade = cv2.CascadeClassifier(path)
                        if not self.eye_cascade.empty():
                            logger.info(f"눈 감지기 로드 성공: {path}")
                            break
                        else:
                            logger.warning(f"눈 감지기 로드 실패 (빈 분류기): {path}")
                    else:
                        logger.debug(f"파일이 존재하지 않음: {path}")
                except Exception as e:
                    logger.debug(f"눈 감지기 로드 시도 실패: {path}, 오류: {e}")
                    continue
            
            if self.eye_cascade is None or self.eye_cascade.empty():
                logger.warning("눈 감지기 로드 실패, 눈 감지 기능을 사용할 수 없습니다.")
                self.eye_cascade = None
            
            # ORB 특징점 추출기 (얼굴 정렬용)
            self.orb = cv2.ORB_create(nfeatures=1000)
            
            # BF 매처 (특징점 매칭용)
            self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            
            logger.info("얼굴 합성기 초기화 완료")
            
        except Exception as e:
            logger.error(f"얼굴 합성기 초기화 실패: {e}")
            raise
    
    def load_face_image(self, face_path: str) -> np.ndarray:
        """사용자 얼굴 이미지 로드 및 전처리"""
        logger.info(f"얼굴 이미지 로드 중: {face_path}")
        
        # 파일 존재 확인
        if not os.path.exists(face_path):
            raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {face_path}")
        
        # 이미지 로드 (한글 경로 지원)
        face_img = imread_unicode(face_path)
        if face_img is None:
            raise ValueError(f"이미지를 로드할 수 없습니다: {face_path}")
        
        # 그레이스케일 변환
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        
        # 얼굴 감지
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) == 0:
            raise ValueError("이미지에서 얼굴을 감지할 수 없습니다. 더 선명한 얼굴 이미지를 사용해주세요.")
        
        # 가장 큰 얼굴 선택
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # 얼굴 영역 추출 (여백 추가)
        margin = 20
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(w + 2 * margin, face_img.shape[1] - x)
        h = min(h + 2 * margin, face_img.shape[0] - y)
        
        face_img = face_img[y:y+h, x:x+w]
        
        logger.info(f"얼굴 이미지 전처리 완료 - 크기: {face_img.shape}")
        return face_img
    
    def extract_face_features(self, image: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """이미지에서 얼굴 특징점 추출"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 얼굴 감지
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5)
        
        if len(faces) == 0:
            return None, None
        
        # 첫 번째 얼굴 선택
        x, y, w, h = faces[0]
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = image[y:y+h, x:x+w]
        
        # 눈 감지
        eyes = []
        if self.eye_cascade is not None:
            eyes = self.eye_cascade.detectMultiScale(roi_gray)
        
        return faces[0], eyes
    
    def align_faces(self, source_face: np.ndarray, target_face: np.ndarray) -> np.ndarray:
        """얼굴 정렬 및 크기 조정"""
        # 얼굴 크기 맞추기
        target_height, target_width = target_face.shape[:2]
        source_resized = cv2.resize(source_face, (target_width, target_height))
        
        # 그레이스케일 변환
        source_gray = cv2.cvtColor(source_resized, cv2.COLOR_BGR2GRAY)
        target_gray = cv2.cvtColor(target_face, cv2.COLOR_BGR2GRAY)
        
        try:
            # 키포인트와 디스크립터 추출
            kp1, des1 = self.orb.detectAndCompute(source_gray, None)
            kp2, des2 = self.orb.detectAndCompute(target_gray, None)
            
            if des1 is not None and des2 is not None and len(des1) > 10 and len(des2) > 10:
                # 특징점 매칭
                matches = self.bf_matcher.match(des1, des2)
                
                # 좋은 매칭만 선택
                matches = sorted(matches, key=lambda x: x.distance)
                good_matches = matches[:min(20, len(matches))]
                
                if len(good_matches) >= 4:
                    # 매칭된 키포인트 추출
                    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                    
                    # 호모그래피 변환
                    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                    
                    if H is not None:
                        # 이미지 변환
                        source_resized = cv2.warpPerspective(source_resized, H, (target_width, target_height))
                        logger.debug("얼굴 정렬 완료")
        
        except Exception as e:
            logger.warning(f"얼굴 정렬 중 오류 발생: {e}")
        
        return source_resized
    
    def create_face_mask(self, face_rect: Tuple[int, int, int, int], image_shape: Tuple[int, int]) -> np.ndarray:
        """얼굴 영역 마스크 생성"""
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        
        x, y, w, h = face_rect
        
        # 경계 확인
        x = max(0, x)
        y = max(0, y)
        w = min(w, image_shape[1] - x)
        h = min(h, image_shape[0] - y)
        
        if w > 0 and h > 0:
            # 타원형 마스크 생성 (더 자연스러운 얼굴 모양)
            center = (x + w // 2, y + h // 2)
            axes = (int(w * 0.45), int(h * 0.45))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        
        return mask
    
    def blend_faces(self, source_face: np.ndarray, target_face: np.ndarray, 
                    mask: np.ndarray, blend_ratio: float = 0.7) -> np.ndarray:
        """얼굴 블렌딩 및 자연스러운 합성"""
        # 마스크를 사용한 블렌딩
        blended = cv2.addWeighted(
            source_face.astype(np.float32), blend_ratio,
            target_face.astype(np.float32), 1 - blend_ratio, 0
        )
        
        # 경계 부드럽게 처리
        kernel = np.ones((5, 5), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel, iterations=2)
        mask_blurred = cv2.GaussianBlur(mask_dilated, (15, 15), 0)
        
        # 마스크를 사용한 최종 블렌딩
        mask_normalized = mask_blurred.astype(np.float32) / 255.0
        result = (blended * mask_normalized[:, :, np.newaxis] + 
                 target_face * (1 - mask_normalized[:, :, np.newaxis]))
        
        return result.astype(np.uint8)
    
    def process_video_frame(self, frame: np.ndarray, source_face: np.ndarray, 
                          blend_ratio: float = 0.7) -> np.ndarray:
        """비디오 프레임에서 얼굴 합성 처리"""
        # 프레임에서 얼굴 감지
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) == 0:
            return frame
        
        # 각 감지된 얼굴에 대해 처리
        for (x, y, w, h) in faces:
            # 얼굴 영역 추출
            target_face = frame[y:y+h, x:x+w]
            
            # 얼굴 정렬
            aligned_source = self.align_faces(source_face, target_face)
            
            # 마스크 생성
            mask = self.create_face_mask((0, 0, w, h), (h, w))
            
            # 얼굴 합성
            swapped_face = self.blend_faces(aligned_source, target_face, mask, blend_ratio)
            
            # 결과를 원본 프레임에 적용
            frame[y:y+h, x:x+w] = swapped_face
        
        return frame
    
    def process_video(self, video_path: str, face_path: str, output_path: str, 
                     blend_ratio: float = 0.7, max_frames: Optional[int] = None, 
                     progress_callback=None):
        """비디오 전체 처리 및 얼굴 합성"""
        logger.info("비디오 처리 시작")
        
        # 얼굴 이미지 로드
        source_face = self.load_face_image(face_path)
        
        # 비디오 로드 (한글 경로 지원)
        video = create_videocapture_unicode(video_path)
        if video is None or not video.isOpened():
            raise ValueError(f"비디오 파일을 열 수 없습니다: {video_path}")
        
        # 비디오 정보 확인
        if video.get(cv2.CAP_PROP_FRAME_COUNT) <= 0:
            video.release()
            raise ValueError(f"비디오 파일이 손상되었거나 지원되지 않는 형식입니다: {video_path}")
        
        # 비디오 정보 가져오기
        fps = video.get(cv2.CAP_PROP_FPS)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 최대 프레임 수 제한
        if max_frames and max_frames < total_frames:
            total_frames = max_frames
            logger.info(f"처리할 프레임 수를 {max_frames}개로 제한합니다.")
        
        logger.info(f"비디오 정보 - 해상도: {width}x{height}, FPS: {fps}, 총 프레임: {total_frames}")
        
        # 출력 비디오 설정
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            raise ValueError(f"출력 비디오 파일을 생성할 수 없습니다: {output_path}")
        
        frame_count = 0
        processed_frames = 0
        
        try:
            while True:
                ret, frame = video.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # 최대 프레임 수 체크
                if max_frames and frame_count > max_frames:
                    break
                
                # 진행률 표시
                if frame_count % 30 == 0:  # 30프레임마다 진행률 출력
                    progress = (frame_count / total_frames) * 100
                    logger.info(f"진행률: {progress:.1f}% ({frame_count}/{total_frames})")
                
                # GUI 콜백 호출
                if progress_callback:
                    progress_callback(frame_count, total_frames, "프레임 처리 중")
                
                # 프레임 처리
                processed_frame = self.process_video_frame(frame, source_face, blend_ratio)
                
                # 출력 비디오에 프레임 추가
                out.write(processed_frame)
                processed_frames += 1
        
        except KeyboardInterrupt:
            logger.info("사용자에 의해 처리가 중단되었습니다.")
        
        finally:
            # 리소스 정리
            video.release()
            out.release()
            
            # 임시 파일 정리 (한글 경로 처리 시 생성된 경우)
            if hasattr(video, '_temp_filename') and os.path.exists(video._temp_filename):
                try:
                    os.remove(video._temp_filename)
                    logger.debug(f"임시 파일 삭제: {video._temp_filename}")
                except Exception as e:
                    logger.warning(f"임시 파일 삭제 실패: {e}")
        
        logger.info(f"비디오 처리 완료: {output_path} (처리된 프레임: {processed_frames})")
        return processed_frames

def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(
        description="비디오 얼굴 합성 프로그램",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  python face_swab.py --video input.mp4 --face face.jpg --output result.mp4
  python face_swab.py --video input.mp4 --face face.jpg --output result.mp4 --blend 0.8
  python face_swab.py --video input.mp4 --face face.jpg --output result.mp4 --max-frames 1000
        """
    )
    
    parser.add_argument("--video", required=True, 
                       help="대상 비디오 파일 경로 (MP4, AVI, MOV)")
    parser.add_argument("--face", required=True, 
                       help="합성할 얼굴 이미지 경로 (JPG, PNG, BMP)")
    parser.add_argument("--output", required=True, 
                       help="출력 비디오 파일 경로")
    parser.add_argument("--blend", type=float, default=0.7, 
                       help="얼굴 블렌딩 비율 (0.0-1.0, 기본값: 0.7)")
    parser.add_argument("--max-frames", type=int, 
                       help="처리할 최대 프레임 수 (테스트용)")
    parser.add_argument("--verbose", "-v", action="store_true", 
                       help="상세 로그 출력")
    
    args = parser.parse_args()
    
    # 로그 레벨 설정
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # 입력 파일 존재 확인
    if not os.path.exists(args.video):
        logger.error(f"비디오 파일을 찾을 수 없습니다: {args.video}")
        return 1
    
    if not os.path.exists(args.face):
        logger.error(f"얼굴 이미지 파일을 찾을 수 없습니다: {args.face}")
        return 1
    
    # 출력 디렉토리 생성
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as e:
            logger.error(f"출력 디렉토리 생성 실패: {e}")
            return 1
    
    # 블렌딩 비율 검증
    if not 0.0 <= args.blend <= 1.0:
        logger.error("블렌딩 비율은 0.0과 1.0 사이여야 합니다.")
        return 1
    
    try:
        # 얼굴 합성 객체 생성
        face_swapper = FaceSwapper()
        
        # 비디오 처리
        processed_frames = face_swapper.process_video(
            args.video, 
            args.face, 
            args.output, 
            args.blend,
            args.max_frames
        )
        
        logger.info("=" * 50)
        logger.info("🎉 모든 처리가 완료되었습니다!")
        logger.info(f"📁 결과 파일: {args.output}")
        logger.info(f"🎬 처리된 프레임: {processed_frames}")
        logger.info("=" * 50)
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("사용자에 의해 프로그램이 중단되었습니다.")
        return 1
    except FileNotFoundError as e:
        logger.error(f"파일을 찾을 수 없습니다: {e}")
        return 1
    except ValueError as e:
        logger.error(f"입력 값 오류: {e}")
        return 1
    except Exception as e:
        logger.error(f"예상치 못한 오류 발생: {str(e)}")
        logger.error("자세한 오류 정보를 확인하려면 --verbose 옵션을 사용하세요.")
        return 1

if __name__ == "__main__":
    exit(main())
