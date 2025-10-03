import cv2, mediapipe as mp, os, time, threading, numpy as np, shutil, sys
from moviepy.editor import VideoFileClip
from ffpyplayer.player import MediaPlayer
from sklearn.cluster import KMeans

# --- CONFIG ---
VIDEO_FILE = "dance.mp4"
AUDIO_FILE = "temp_audio.mp3"
VISIBILITY_THRESHOLD = 0.55
K_COLORS = 16
ASCII_CHARS = np.array(list(" .:;!lI&@#"))
BRAILLE_BASE = 0x2800

# --- UTILITIES ---
def rgb_to_ansi(r,g,b): return f"\x1b[38;2;{r};{g};{b}m"
def reset_ansi(): return "\x1b[0m"

# --- VIDEO PROCESSOR ---
class VideoProcessor:
    def __init__(self, video_file, audio_file):
        if not os.path.exists(video_file): raise FileNotFoundError(video_file)
        self.cap = cv2.VideoCapture(video_file)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.frame_count / self.fps
        self.player = None
        if audio_file: self._init_audio(video_file, audio_file)

    def _init_audio(self, video_file, audio_file):
        if not os.path.exists(audio_file):
            with VideoFileClip(video_file) as clip:
                if clip.audio: clip.audio.write_audiofile(audio_file, codec="mp3", logger=None)
        if os.path.exists(audio_file):
            self.player = MediaPlayer(audio_file)
            threading.Thread(target=self._play_audio_thread, daemon=True).start()

    def _play_audio_thread(self):
        while True:
            frame, val = self.player.get_frame()
            if val in ['eof','paused']: break
            time.sleep(val or 0.005)

    def get_frame(self):
        return self.cap.read()
    def release(self): self.cap.release()

# --- BRAILLE RENDERER ---
class BrailleRenderer:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.braille_w, self.braille_h = width*2, height*4
        self.dot_map = np.array([[1,8],[2,16],[4,32],[64,128]],dtype=np.uint16)

    def _spotlight_background(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h,w = gray.shape
        cx,cy = w//2,h//2
        Y,X = np.ogrid[:h,:w]
        dist = np.sqrt((X-cx)**2 + (Y-cy)**2)
        mask = np.clip((dist/np.sqrt(cx**2+cy**2))*1.5,0,1)
        spotlight = np.clip(gray.astype(float)/255*(1-mask),0,1)
        resized = cv2.resize(spotlight,(self.w,self.h))
        norm = (resized*(len(ASCII_CHARS)-1)).astype(int)
        return ASCII_CHARS[norm]

    def _pose_mask_3d(self, landmarks, frame_shape):
        mask = np.zeros(frame_shape[:2],dtype=np.uint8)
        h,w = frame_shape[:2]
        coords = {i:(int(lm.x*w), int(lm.y*h), lm.z) for i,lm in enumerate(landmarks.landmark) if lm.visibility>VISIBILITY_THRESHOLD}
        connections = [
            [11,12,24,23], [11,13,15], [12,14,16], [23,25,27], [24,26,28]
        ]
        base_thick = max(2,int(w/120))
        for pts in connections:
            points = [coords.get(p) for p in pts]
            if all(points):
                if len(points)==4:
                    cv2.fillConvexPoly(mask,np.array([(p[0],p[1]) for p in points]),255)
                else:
                    for i in range(len(points)-1):
                        p1,p2 = points[i],points[i+1]
                        z_avg = (p1[2]+p2[2])/2
                        thick = max(1,int(base_thick/(1+max(0,z_avg)*5)))
                        cv2.line(mask,(p1[0],p1[1]),(p2[0],p2[1]),255,thick)
        if 0 in coords:  
            p = coords[0]; r = max(4,int(h*0.025))
            cv2.circle(mask,(p[0],p[1]-r//2),r,255,-1)
        return mask

    def _to_braille(self, img, bg_ascii):
        h,w,_ = img.shape
        pixels = img.reshape(h//4,4,w//2,2,3).transpose(0,2,1,3,4)
        is_set = pixels.sum(axis=4)>0
        bits = np.tensordot(is_set,self.dot_map,axes=([2,3],[0,1])).astype(np.uint16)
        counts = is_set.sum(axis=(2,3)); counts[counts==0]=1
        avg_colors = (pixels*is_set[...,None]).sum(axis=(2,3))/counts[...,None]
        y_idx,x_idx = np.nonzero(bits)
        output = np.array(bg_ascii)
        for y,x in zip(y_idx,x_idx):
            r,g,b = avg_colors[y,x,2], avg_colors[y,x,1], avg_colors[y,x,0]
            output[y,x] = f"\x1b[38;2;{int(r)};{int(g)};{int(b)}m{chr(BRAILLE_BASE+bits[y,x])}"
        return ["".join(row) for row in output]

    def render(self, frame, landmarks, palette):
        bg_ascii = self._spotlight_background(frame)
        if landmarks:
            mask = self._pose_mask_3d(landmarks, frame.shape)
            dancer = cv2.bitwise_and(frame,frame,mask=mask)
            pixels = dancer.reshape(-1,3).astype(np.float32)
            dists = np.sqrt(((pixels[:,None]-palette)**2).sum(axis=2))
            labels = np.argmin(dists,axis=1)
            mapped = palette[labels].reshape(dancer.shape).astype(np.uint8)
            braille_input = cv2.resize(mapped,(self.braille_w,self.braille_h),interpolation=cv2.INTER_NEAREST)
            return "\n".join(self._to_braille(braille_input,bg_ascii))+reset_ansi()
        return "\n".join("".join(row) for row in bg_ascii)+reset_ansi()

# --- PALETTE GENERATION ---
def generate_palette(video_file, num_frames, num_colors):
    cap = cv2.VideoCapture(video_file)
    pose = mp.solutions.pose.Pose(min_detection_confidence=0.5,min_tracking_confidence=0.5)
    colors=[]
    frames_to_process=int(min(num_frames,cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    for i in range(frames_to_process):
        success,frame=cap.read()
        if not success: break
        if i%max(1,frames_to_process//50)==0:
            results=pose.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            if results.pose_landmarks:
                h,w=frame.shape[:2]
                coords={i:(int(lm.x*w),int(lm.y*h)) for i,lm in enumerate(results.pose_landmarks.landmark) if lm.visibility>0.5}
                pts=[coords.get(p) for p in [11,12,23,24]]
                if all(pts):
                    mask=np.zeros(frame.shape[:2],dtype=np.uint8)
                    cv2.fillConvexPoly(mask,np.array(pts,dtype=np.int32),255)
                    c=frame[mask.astype(bool)]
                    if c.shape[0]>0: colors.append(c[np.random.choice(c.shape[0],min(1000,c.shape[0]),replace=False)])
    cap.release(); pose.close()
    if not colors: return np.array([[0,0,0],[255,255,255]],dtype=np.uint8)
    return KMeans(n_clusters=num_colors,n_init=3,random_state=0).fit(np.vstack(colors)).cluster_centers_.astype(np.uint8)

# --- MAIN ---
def main():
    try: term_cols,term_rows=shutil.get_terminal_size((120,40))
    except: term_cols,term_rows=119,39
    w,h=term_cols-1,term_rows-1

    palette=generate_palette(VIDEO_FILE,300,K_COLORS)
    video=VideoProcessor(VIDEO_FILE,AUDIO_FILE)
    renderer=BrailleRenderer(w,h)
    pose_est=mp.solutions.pose.Pose(min_detection_confidence=0.3,min_tracking_confidence=0.3,model_complexity=0)

    print("Starting Rickroll in ASCII... Ctrl+C to stop.")
    time.sleep(1)

    start_time=time.time()

    try:
        while True:
            success, frame = video.get_frame()
            if not success: break

            # Get video timestamp (ms -> sec)
            vid_time = video.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            real_time = time.time() - start_time
            drift = vid_time - real_time

            # If video ahead of audio/real time, wait
            if drift > 0:
                time.sleep(drift)

            results=pose_est.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            output = renderer.render(frame, results.pose_landmarks, palette)

            sys.stdout.write(f"\x1b[2J\x1b[H{output}")
            sys.stdout.flush()

    except KeyboardInterrupt: print("\nStopped by user.")
    finally:
        video.release(); pose_est.close()
        print("Resources released.")

if __name__=="__main__": main()
