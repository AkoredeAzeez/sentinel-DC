class Timer:
    fps: int
    frame: int
    
    def __init__(self, fps: int = 30):
        self.fps = fps
        self.frame = 0
    
    def tick(self):
        self.frame += 1

    def time(self) -> float:
        return self.frames_to_seconds(self.frame)
    
    def frames_to_seconds(self, frames: int) -> float:
        """Convert frame count to seconds"""
        return frames / self.fps
    
    def seconds_to_frames(self, seconds: float) -> int:
        """Convert seconds to frame count"""
        return int(seconds * self.fps)
    
    def reset(self):
        self.frame = 0