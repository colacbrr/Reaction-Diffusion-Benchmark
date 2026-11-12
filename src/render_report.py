"""Render the report's small Markdown subset using ReportLab and DejaVu fonts."""
from html import escape
import os
from pathlib import Path
import re


def render_markdown(source: Path, output: Path, root: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image, Preformatted
    candidates=[Path(os.environ.get('RD_FONT_DIR','/usr/share/fonts/TTF')),
                Path('/usr/share/fonts/truetype/dejavu')]
    fonts=next((p for p in candidates if (p/'DejaVuSerif.ttf').exists()),None)
    if fonts is None:
        raise RuntimeError('Install DejaVu fonts or set RD_FONT_DIR')
    for name,file in [('Body','DejaVuSerif.ttf'),('Heading','DejaVuSans-Bold.ttf'),
                      ('Sans','DejaVuSans.ttf'),('Code','DejaVuSansMono.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    body=ParagraphStyle('body',fontName='Body',fontSize=9.4,leading=14,spaceAfter=8)
    heading=ParagraphStyle('heading',fontName='Heading',fontSize=13,leading=18,spaceBefore=10,spaceAfter=8,keepWithNext=True)
    subheading=ParagraphStyle('subheading',parent=heading,fontSize=10.5,leading=15)
    cell=ParagraphStyle('cell',fontName='Sans',fontSize=8.2,leading=11)
    cell_head=ParagraphStyle('cellhead',parent=cell,fontName='Heading')
    code=ParagraphStyle('code',fontName='Code',fontSize=7.7,leading=10,spaceAfter=10)
    title_style=ParagraphStyle('title',fontName='Heading',fontSize=21,leading=27,spaceAfter=12)
    subtitle_style=ParagraphStyle('subtitle',fontName='Sans',fontSize=11,leading=16,spaceAfter=9)
    lines=source.read_text().splitlines()
    end=lines.index('---',1)
    metadata={}
    for line in lines[1:end]:
        if ':' in line and not line.startswith(' '):
            key,value=line.split(':',1);metadata[key]=value.strip().strip('"')
    story=[Paragraph(escape(metadata['title']),title_style),
           Paragraph(escape(metadata['subtitle']),subtitle_style),
           Paragraph(escape(metadata['date']),subtitle_style),Spacer(1,8)]
    width=A4[0]-42*mm
    i=end+1
    while i<len(lines):
        line=lines[i].strip()
        if not line:
            i+=1;continue
        if line=='\\newpage':
            story.append(PageBreak());i+=1;continue
        if line.startswith('#'):
            level=len(line)-len(line.lstrip('#'))
            story.append(Paragraph(escape(line.lstrip('#').strip()),heading if level==1 else subheading));i+=1;continue
        if line.startswith('```'):
            i+=1;block=[]
            while i<len(lines) and not lines[i].startswith('```'):
                block.append(lines[i]);i+=1
            story.append(Preformatted('\n'.join(block),code));i+=1;continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                values=[x.strip() for x in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',v) for v in values):
                    rows.append(values)
                i+=1
            n=len(rows[0]);first=60 if rows[0][0]=='Fastmath' else (48 if n==6 else 30)
            table=Table([[Paragraph(escape(value),cell_head if index==0 else cell) for value in row]
                         for index,row in enumerate(rows)],colWidths=[first]+[(width-first)/(n-1)]*(n-1),repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7eef3')),
                ('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#41576a')),
                ('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d8dde2')),
                ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),
                ('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),
                ('BOTTOMPADDING',(0,0),(-1,-1),6)]))
            story.extend([table,Spacer(1,10)]);continue
        if line.startswith('![]('):
            path=line.split('(',1)[1].split(')',1)[0]
            if path.endswith('distribution_n256.svg'):
                story.extend([distribution_drawing(root),Spacer(1,8)]);i+=1;continue
            picture=Image(str(root/path),width=140*mm,height=85*mm,kind='proportional')
            picture.hAlign='CENTER'
            story.extend([picture,Spacer(1,8)]);i+=1;continue
        paragraph=[line];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','```','|','![](','\\newpage')):
            paragraph.append(lines[i].strip());i+=1
        story.append(Paragraph(escape(' '.join(paragraph)),body))
    def footer(canvas,doc):
        canvas.setFont('Sans',8);canvas.setFillColor(colors.HexColor('#526473'))
        canvas.drawString(21*mm,13*mm,'Reaction-Diffusion Benchmark | 2026-11-09')
        canvas.drawRightString(A4[0]-21*mm,13*mm,str(doc.page))
    document=SimpleDocTemplate(str(output),pagesize=A4,rightMargin=21*mm,leftMargin=21*mm,
                               topMargin=17*mm,bottomMargin=22*mm,
                               title=metadata['title'],author='Reaction-Diffusion Benchmark')
    document.build(story,onFirstPage=footer,onLaterPages=footer)


def distribution_drawing(root: Path):
    """Readable vector panel for N=256; every plotted time comes from raw CSV."""
    import csv
    import math
    import statistics
    from reportlab.graphics.shapes import Drawing, Line, Rect, Circle, String
    from reportlab.lib import colors
    with (root/'results/p1-parallel-controlled-20261108/rd_benchmark_results.csv').open() as f:
        rows=list(csv.DictReader(f))
    drawing=Drawing(465,200)
    def x(value):
        return 135+(math.log10(value)-math.log10(15))/(math.log10(110)-math.log10(15))*315
    for tick in (20,30,50,100):
        position=x(tick)
        drawing.add(Line(position,34,position,173,strokeColor=colors.HexColor('#e1e6ea'),strokeWidth=.5))
        drawing.add(String(position,20,str(tick),fontName='Sans',fontSize=8,textAnchor='middle'))
    drawing.add(String(290,3,'Timp [ms] - scară logaritmică',fontName='Sans',fontSize=8,textAnchor='middle'))
    drawing.add(String(135,187,'N=256 - măsurători individuale și mediane',fontName='Heading',fontSize=9))
    def quantile(values,p):
        a=sorted(values);index=(len(a)-1)*p;i=int(index);fraction=index-i
        return a[i]*(1-fraction)+a[min(i+1,len(a)-1)]*fraction
    for backend,label,y,color in (
        ('numpy','NumPy',150,'#267bb6'),
        ('numba_cpu_strict','Numba paralel',100,'#e78121'),
        ('numba_serial_strict','Numba serial',50,'#369a39'),
    ):
        values=[float(r['runtime_s'])*1000 for r in rows if r['backend']==backend and int(r['size'])==256]
        drawing.add(String(5,y+2,label,fontName='Sans',fontSize=9))
        drawing.add(String(5,y-11,f'n={len(values)}, fastmath off' if backend!='numpy' else f'n={len(values)}',fontName='Sans',fontSize=7.5))
        lo,hi=x(min(values)),x(max(values));q1,q3=x(quantile(values,.25)),x(quantile(values,.75))
        drawing.add(Line(lo,y,hi,y,strokeColor=colors.black,strokeWidth=.7))
        for end in (lo,hi):drawing.add(Line(end,y-7,end,y+7,strokeColor=colors.black,strokeWidth=.7))
        drawing.add(Rect(q1,y-10,q3-q1,20,fillColor=colors.HexColor('#edf2f5'),strokeColor=colors.HexColor(color),strokeWidth=.6))
        median=x(statistics.median(values))
        drawing.add(Line(median,y-10,median,y+10,strokeColor=colors.black,strokeWidth=1.7))
        for index,value in enumerate(values):
            offset=-5+10*index/max(1,len(values)-1)
            drawing.add(Circle(x(value),y+offset,2.3,fillColor=colors.HexColor(color),strokeColor=colors.white,strokeWidth=.3))
    return drawing
