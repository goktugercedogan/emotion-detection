from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
import torch

VERSION='en16k-vad6.2-margin200-v1'
class AudioProcessor:
    def __init__(self):
        from silero_vad import load_silero_vad, get_speech_timestamps
        self.vad=load_silero_vad(onnx=False).cpu().eval()
        self.get_speech=get_speech_timestamps
    def __call__(self,path,return_info=False):
        if Path(path).stat().st_size<1024:
            if b'git-lfs' in Path(path).read_bytes(): raise ValueError('LFS pointer, not audio')
        try:y,sr=sf.read(path,dtype='float32',always_2d=True)
        except (sf.LibsndfileError,RuntimeError):
            import subprocess, shutil
            if not shutil.which('ffmpeg'):raise ValueError('Unsupported audio format; install ffmpeg or upload WAV')
            result=subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(path),'-t','121','-f','f32le','-ac','1','-ar','16000','pipe:1'],capture_output=True,timeout=45)
            if result.returncode:raise ValueError('Corrupt or unsupported audio')
            y=np.frombuffer(result.stdout,dtype='<f4').copy()[:,None];sr=16000
        if not np.isfinite(y).all() or len(y)==0: raise ValueError('Invalid/nonfinite audio')
        if len(y)/sr>120: raise ValueError('Recording exceeds 120 seconds')
        clipping=float((np.abs(y)>=0.999).mean()); y=y.mean(axis=1)
        y=librosa.resample(y,orig_sr=sr,target_sr=16000) if sr!=16000 else y
        original=y.copy()
        speech=self.get_speech(torch.from_numpy(y),self.vad,sampling_rate=16000,threshold=0.35,
            min_speech_duration_ms=100,min_silence_duration_ms=200,speech_pad_ms=0)
        duration=sum(s['end']-s['start'] for s in speech)/16000
        if not speech: raise ValueError('No speech detected')
        # Trim outer silence only, retaining all internal pauses and 200ms context.
        y=y[max(0,speech[0]['start']-3200):min(len(y),speech[-1]['end']+3200)]
        if duration<0.3: raise ValueError('Insufficient speech')
        info={'speech_s':duration,'trimmed_s':len(y)/16000,'original_s':len(original)/16000,
              'clipping_fraction':clipping,'rms':float(np.sqrt(np.mean(y*y))),'preprocessing_version':VERSION}
        return (y,info) if return_info else y

def windows(y,training=False,rng=None):
    n=128000
    if len(y)<=n:return [(y,len(y))]
    if training:
        start=int(rng.integers(0,len(y)-n+1));return [(y[start:start+n],n)]
    # Non-overlapping windows, duration-weighted utterance logit aggregation.
    return [(y[i:i+n],len(y[i:i+n])) for i in range(0,len(y),n)]

def feature(y,kind):
    mel=librosa.feature.melspectrogram(y=y,sr=16000,n_fft=512,hop_length=160,win_length=400,n_mels=128,fmin=20,fmax=8000,power=2)
    logmel=librosa.power_to_db(mel,ref=1.0,top_db=80).astype('float32')
    if kind=='cnn':return logmel
    return librosa.feature.mfcc(S=logmel,n_mfcc=40).astype('float32')

def normalize_wave(y):
    return ((y-y.mean())/np.sqrt(y.var()+1e-7)).astype('float32')
