#!/bin/bash
# poster into frame 0, master the audio, mux; checks the frame count
cd "$(dirname "$0")"; FF=${FF:-$(uv run -q --with imageio-ffmpeg python -c 'import imageio_ffmpeg as i;print(i.get_ffmpeg_exe())')}
N=1320 P=01230; [ "$(ls out/*.jpg | wc -l)" = $N ] || { echo "frames missing"; exit 1; }
cp out/$P.jpg ../brag.jpg; rm -rf enc; mkdir enc; (cd enc && ln -s ../out/*.jpg .); ln -sf ../out/$P.jpg enc/00000.jpg
"$FF" -y -loglevel error -i music.wav -af "highshelf=f=4500:g=4,loudnorm=I=-14:TP=-1.2:LRA=9:linear=true,aresample=48000" -c:a pcm_s16le master.wav
"$FF" -y -loglevel error -framerate 60 -i enc/%05d.jpg -i master.wav -vf "noise=alls=2:allf=t,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -c:v libx264 -preset medium -crf 18 -maxrate 20M -bufsize 40M -profile:v high -g 120 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 256k -movflags +faststart -t 22 ../brag.mp4
got=$("$FF" -hide_banner -i ../brag.mp4 -map 0:v -f null - 2>&1 | tr '\r' '\n' | grep -o "frame= *[0-9]*" | tail -1 | grep -o "[0-9]*$")
[ "$got" = $N ] || { echo "BAD: $got frames"; exit 1; }; echo "ok: $got frames"
"$FF" -hide_banner -i ../brag.mp4 -af ebur128=peak=true -f null - 2>&1 | grep -E 'Duration|Stream|I:|Peak:' 
