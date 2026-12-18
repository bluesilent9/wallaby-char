"""The interactive standing body used by the tissue editors."""
from functools import lru_cache
from pathlib import Path

import gi
gi.require_version('Gtk','3.0')
gi.require_version('Gdk','3.0')
from gi.repository import Gdk, Gtk
import numpy as np

from distribution import (BONES, BONE_DEFAULT, FAT, FAT_DEFAULT, MUSCLE, MUSCLE_DEFAULT,
                          bone_allocation, reallocate)
from dataclasses import replace
from engine import feasible, masses, sample_skeleton


@lru_cache(maxsize=2)
def preview_asset(sex):
    path=Path(__file__).with_name('assets')/f'distribution-{sex}.npz'
    with np.load(path) as data:
        return {key:data[key] for key in data.files}


class DragSlider:
    """A read-only tooltip with a slider driven by the current pointer grab."""

    def __init__(self,widget,event,label,maximum,value):
        self.popover=Gtk.Popover.new(widget)
        self.popover.set_modal(False)
        self.popover.set_position(Gtk.PositionType.TOP)
        self.popover.set_pointing_to(Gdk.Rectangle(x=int(event.x),y=int(event.y),width=1,height=1))
        self.popover.get_style_context().add_class('render-settings')
        box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=4,border_width=9)
        self.label=Gtk.Label(label=label)
        self.readout=Gtk.Label()
        self.scale=Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL,0,max(1,maximum),1)
        self.scale.set_draw_value(False)
        self.scale.set_can_focus(False)
        self.scale.set_size_request(146,-1)
        box.pack_start(self.label,False,False,0)
        box.pack_start(self.scale,False,False,0)
        box.pack_start(self.readout,False,False,0)
        self.popover.add(box)
        self.set_value(value)
        box.show_all()
        self.popover.popup()

    def set_value(self,value,text=None):
        self.scale.set_value(value)
        self.readout.set_text(text if text is not None else f'{value}%')

    def close(self):
        self.popover.destroy()


class TissuePreview(Gtk.DrawingArea):
    def __init__(self,kind,get_config,update,max_cup):
        super().__init__(height_request=354,width_request=240)
        self.kind=kind
        self.get_config=get_config
        self.update=update
        self.max_cup=max_cup
        self.regions={'fat':FAT,'muscle':MUSCLE,'bone':BONES}[kind]
        self.defaults={'fat':FAT_DEFAULT,'muscle':MUSCLE_DEFAULT,'bone':BONE_DEFAULT}[kind]
        self.attribute=f'{kind}_distribution'
        self.yaw=-.30
        self.hover=None
        self.hit=None
        self.drag=None
        self.tooltip=None
        self.add_events(Gdk.EventMask.POINTER_MOTION_MASK|Gdk.EventMask.LEAVE_NOTIFY_MASK|
                        Gdk.EventMask.BUTTON_PRESS_MASK|Gdk.EventMask.BUTTON_RELEASE_MASK)
        for name,handler in (('draw',self.draw_body),('motion-notify-event',self.motion_event),
                             ('leave-notify-event',self.leave),('button-press-event',self.press),
                             ('button-release-event',self.release),('unmap',self.unmap_preview)):
            self.connect(name,handler)

    def draw_body(self,_widget,context):
        context.set_source_rgb(.085,.125,.162)
        context.paint()
        config=self.get_config()
        if config is None:
            return False
        allocation=getattr(config,self.attribute)
        if self.kind=='bone':
            fitted,faces,regions=sample_skeleton(config.sex,allocation)
            baseline=np.asarray(self.defaults)
            delta=np.asarray(allocation)-baseline
            female=False
        else:
            data=preview_asset(config.sex)
            vertices,faces,regions,centres,gain=(data[f'{self.kind}_{key}'] for key in
                                                   ('vertices','faces','regions','centres','gain'))
            female=config.sex=='female' and self.kind=='fat'
            if female:
                allocation=(*allocation,config.cup)
            baseline=np.asarray((*self.defaults,2) if female else self.defaults)
            delta=np.asarray(allocation,dtype=float)-baseline
            if female:
                reference=masses(replace(config,cup=2))[5]
                residual=masses(config)[5]
                if reference>0.:
                    delta[:-1]+=np.asarray(allocation[:-1])*(residual/reference-1.)
            scale=1.+np.clip(gain*delta[:,None],-.36,.55)
            if female:
                anchors=data['cup_scale']
                scale[-1]=[np.interp(config.cup,anchors[:,0],axis) for axis in anchors[:,1:].T]
            fitted=centres+(vertices-centres)*scale[regions]
        cs,sn=np.cos(self.yaw),np.sin(self.yaw)
        view=fitted@np.asarray(((cs,-sn,0),(sn,cs,0),(0,0,1)))
        width,height=self.get_allocated_width(),self.get_allocated_height()
        zoom=min((height-14)/1.67,width/(1.78 if self.kind=='bone' else 1.11))
        screen=np.column_stack((view[:,0]*zoom+width*.5,(height+1.63*zoom)*.5-view[:,2]*zoom))
        triangles=screen[faces]
        depth=view[faces,1].mean(axis=1)
        labels=regions[faces[:,0]]
        edge=triangles[:,1]-triangles[:,0]
        span=triangles[:,2]-triangles[:,0]
        painted=(edge[:,0]*span[:,1]-edge[:,1]*span[:,0])> .045
        order=np.argsort(-depth)
        order=order[painted[order]]
        self.hit=(triangles[order],labels[order])
        normal=np.cross(view[faces[:,1]]-view[faces[:,0]],view[faces[:,2]]-view[faces[:,0]])
        normals=normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-9)
        lights=.72+.27*np.clip(normals@np.array((-.28,-.61,.61)),0.,1.)
        yellow=np.array((1.,.81,.28))
        green=np.array((.20,.93,.55))
        orange=np.array((1.,.44,.25))
        blue=np.array((.29,.67,1.))
        strengths=np.clip(delta/np.maximum(baseline*.75,18),-1.,1.)
        if self.kind=='bone':
            strengths=np.clip(delta/(baseline*.22),-1.,1.)
        if female:
            strengths[-1]=np.clip(delta[-1]/(23. if delta[-1]>0 else 2.),-1.,1.)
        colours=yellow+(np.where((strengths>=0)[:,None],green,orange)-yellow)*np.abs(strengths[:,None])
        if self.hover is not None and self.drag is None:
            colours[self.hover]=blue
        context.push_group()
        context.set_line_width(.42)
        for index in order:
            rgb=colours[labels[index]]*lights[index]
            context.set_source_rgb(*rgb)
            a,b,c=triangles[index]
            context.move_to(*a)
            context.line_to(*b)
            context.line_to(*c)
            context.close_path()
            context.fill_preserve()
            context.stroke()
        context.pop_group_to_source()
        context.paint_with_alpha(.78)
        return False

    def region_at(self,x,y):
        if self.hit is None:
            return None
        triangles,labels=self.hit
        rel=np.array((x,y))-triangles
        side=np.roll(triangles,-1,axis=1)-triangles
        determinant=side[:,:,0]*rel[:,:,1]-side[:,:,1]*rel[:,:,0]
        hits=np.flatnonzero(np.all(determinant>=0.,axis=1))
        return int(labels[hits[-1]]) if len(hits) else None

    def leave(self,_widget,_event):
        if self.drag is None:
            self.hover=None
            self.queue_draw()
        return False

    def press(self,_widget,event):
        config=self.get_config()
        if event.button==1:
            self.drag=(1,None,event.x_root,self.yaw,None)
            self.grab_add()
            return True
        selected=self.region_at(event.x,event.y)
        if event.button!=3 or selected is None or config is None:
            return False
        values=getattr(config,self.attribute)
        if selected==len(self.regions):
            maximum=self.max_cup(config)
            start=config.cup
            title='Australian cup size'
            text=f'{chr(65+start)} · limit {chr(65+maximum)}'
        else:
            maximum=min(1000,self.defaults[selected]*3)
            start=values[selected]
            title=self.regions[selected]
            text=f'{start/10:.1f}% of budget'
        if self.kind=='bone':
            maximum=round(self.defaults[selected]*1.22)
            text=self.bone_readout(selected,start)
        self.hover=selected
        self.dragged=False
        self.press_y=event.y_root
        self.drag=(3,selected,event.x_root,start,values)
        self.tooltip=DragSlider(self,event,title,25 if selected==len(self.regions) else maximum,start)
        self.tooltip.set_value(start,text)
        self.grab_add()
        self.queue_draw()
        return True

    def motion_event(self,_widget,event):
        if self.drag is None:
            picked=self.region_at(event.x,event.y)
            if picked!=self.hover:
                self.hover=picked
                if picked is None:
                    self.set_tooltip_text(None)
                else:
                    self.set_tooltip_text(self.regions[picked] if picked<len(self.regions) else 'Australian cup size')
                self.queue_draw()
            return False
        button,selected,x,start,values=self.drag
        distance=event.x_root-x
        if button==1:
            self.yaw=start+distance*.012
        elif self.dragged or np.hypot(distance,event.y_root-self.press_y)>=4:
            self.dragged=True
            self.adjust_region(selected,start,values,distance)
        self.queue_draw()
        return True

    def bone_readout(self,selected,value):
        return f'{100*value/self.defaults[selected]:.0f}% of default'

    def adjust_region(self,selected,start,values,distance):
        if self.kind=='bone':
            default=self.defaults[selected]
            value=int(np.clip(round(start+distance*default/260),round(default*.78),round(default*1.22)))
            self.update(self.attribute,bone_allocation(values,selected,value))
            self.tooltip.set_value(value,self.bone_readout(selected,value))
        elif selected==len(self.regions):
            config=self.get_config()
            maximum=self.max_cup(config)
            requested=int(np.clip(round(start+distance/7),0,maximum))
            value=min((cup for cup in range(maximum+1) if feasible(replace(config,cup=cup))),
                      default=start,key=lambda cup:abs(cup-requested))
            self.update('cup',value)
            self.tooltip.set_value(value,f'{chr(65+value)} · limit {chr(65+maximum)}')
        else:
            maximum=min(1000,self.defaults[selected]*3)
            value=int(np.clip(round(start+distance*maximum/150),0,maximum))
            self.update(self.attribute,reallocate(values,selected,value))
            self.tooltip.set_value(value,f'{value/10:.1f}% of budget')

    def release(self,_widget,event):
        if self.drag is None or event.button!=self.drag[0]:
            return False
        button,selected,x,_,values=self.drag
        if button==3 and not self.dragged and np.hypot(event.x_root-x,event.y_root-self.press_y)<4:
            if self.kind=='bone':
                self.update(self.attribute,bone_allocation(values,selected,self.defaults[selected]))
            elif selected==len(self.regions):
                config=self.get_config()
                if feasible(replace(config,cup=2)):
                    self.update('cup',2)
            else:
                self.update(self.attribute,reallocate(values,selected,self.defaults[selected]))
        self.end_drag()
        self.hover=self.region_at(event.x,event.y)
        self.queue_draw()
        return True

    def unmap_preview(self,_widget):
        if self.drag is not None:
            self.end_drag()
        self.hover=None
        self.hit=None

    def end_drag(self):
        self.grab_remove()
        self.drag=None
        if self.tooltip is not None:
            self.tooltip.close()
            self.tooltip=None
