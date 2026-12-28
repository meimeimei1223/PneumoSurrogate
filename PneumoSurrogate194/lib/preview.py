"""Local preview in RAS+ with patient right at screen left."""
import nibabel as nib
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def preview(d,out,pose,data):
    im=nib.load(d/'ct.nii.gz')
    vol=np.asarray(im.dataobj)
    sp=np.diag(im.affine)[:3]
    origin=im.affine[:3,3]
    background='#0f1927'
    sheet=Image.new('RGB',(1260,988),background)
    draw=ImageDraw.Draw(sheet)
    title=ImageFont.load_default(size=23)
    f=ImageFont.load_default(size=17)
    white='#eef6ff'
    gold='#ffd235'
    cyan='#3ef9e1'
    pink='#ff74a5'
    def text(x,y,s,col=white,font=f):
        draw.text((x,y),s,fill=col,font=font)
    def pane(x,y,z):
        k=int(np.clip(np.rint((z-origin[2])/sp[2]),0,vol.shape[2]-1))
        a=vol[::-1,::-1,k].T.astype(float)
        raw=Image.fromarray(np.clip((a+250)*255/650,0,255).astype('uint8'))
        span=np.array(raw.size)*sp[:2]
        w,h=np.maximum(1,np.rint(span*(392/span.max())).astype(int))
        left=x+(392-w)//2
        top=y+(392-h)//2
        sheet.paste(raw.resize((w,h)),(left,top))
        def xy(p):
            return tuple([left,top]+(1-(np.array(p[:2])-origin[:2]+sp[:2]*.5)/span)*[w,h])
        return xy
    text(18,10,'CT landmarks   /   R on image left, anterior at top',font=title)
    for i,name in enumerate(['Left iliac crest','Right iliac crest','Xiphoid tip']):
        x=14+420*i
        xy=pane(x,78,pose[i,2])
        text(x,48,name,gold)
        u,v=xy(pose[i])
        draw.ellipse((u-10,v-10,u+10,v+10),outline=gold,width=2)
        for s in [-1,1]:
            draw.line((u+3*s,v,u+16*s,v),fill=gold,width=2)
            draw.line((u,v+3*s,u,v+16*s),fill=gold,width=2)
    text(18,488,'Skin   /   CT slice closest to each sampled row',font=title)
    text(18,527,'Before',cyan)
    text(96,527,'15 mmHg',pink)
    text(198,527,'In-plane projection of 3D motion (1:1). Display only. Check contours and landmarks.')
    g=data['grid']
    xyz=data['xyz']
    post=xyz+data['displacement_15_mm']
    rows=np.unique(g[g[:,0]==2,1])
    for i,j0 in enumerate((0,10,20)):
        j=rows[np.argmin(abs(rows-j0))]
        ix=np.flatnonzero((g[:,0]==2)&(g[:,1]==j))
        x=14+420*i
        xy=pane(x,583,xyz[ix[0],2])
        text(x,555,'Row '+str(j)+'   /   '+str(len(ix))+' of 72 skin points')
        for b in ix:
            u,v=xy(xyz[b])
            a,c=xy(post[b])
            draw.line((u,v,a,c),fill='#fafafa')
            draw.ellipse((u-2,v-2,u+2,v+2),fill=cyan)
            draw.ellipse((a-2,c-2,a+2,c+2),fill=pink)
    sheet.save(out/'preview.png')
