import glob,sys
from PIL import Image,ImageDraw
fs=sorted(glob.glob("still-*.jpg"),key=lambda f:float(f[6:-4])); W=640; C=3
im=Image.new("RGB",(W*C,360*-(-len(fs)//C)))
for i,f in enumerate(fs):
    a=Image.open(f).resize((W,360)); ImageDraw.Draw(a).text((8,342),f[6:-4],fill="white"); im.paste(a,(i%C*W,i//C*360))
im.save(sys.argv[1])
