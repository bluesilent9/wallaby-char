from app import Builder, Gdk, Gtk, VERSION
from gi.repository import GLib
from dataclasses import replace
from distribution import BONE_DEFAULT, FAT_DEFAULT, MUSCLE_DEFAULT, bone_allocation, reallocate
from engine import masses
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
passes=[]
quick=[]
class TestBuilder(Builder):
    def show_quick_preview(self,job,data,width,height):
        result=super().show_quick_preview(job,data,width,height)
        if self.status.get_text().startswith('Preparing Cycles'):
            quick.append(True)
        return result

    def show_preview_pass(self,job,data,samples):
        result=super().show_preview_pass(job,data,samples)
        if self.job is job and self.stack.get_visible_child_name()=='preview':
            passes.append(samples)
        return result

window=TestBuilder()
window.set_default_size(1050,640)
Gtk.Settings.get_default().set_property('gtk-enable-animations',False)
window.show_all()
window.refresh()
phase=0
failures=[]
assert not window.options.get_visible() and not window.actions.get_visible()
assert not any(button.get_active() for button in window.sex_buttons.values())
assert window.pages.get_visible_child_name()=='menu' and not window.gl.get_mapped()
assert not window.export.get_visible()
assert window.version_label.get_mapped()
assert window.version_label.get_text()==f'Version {VERSION}'
assert window.version_label.get_style_context().has_class('menu-home')
assert list(window.menu_buttons)==['generate','load','settings']
window.menu_buttons['load'].clicked()
assert window.pages.get_visible_child_name()=='menu'
settings_dir=TemporaryDirectory()
window.preferences=Path(settings_dir.name)/'settings.json'
window.menu_buttons['settings'].clicked()
assert window.settings_popover.get_visible()
window.mode_buttons['path'].set_active(True)
assert window.view_mode=='simple' and not window.preferences.exists()
window.settings_popover.popdown()
assert window.read_view_mode()=='path' and window.view_mode=='path'
window.menu_buttons['settings'].clicked()
window.mode_buttons['simple'].set_active(True)
window.settings_popover.popdown()
assert window.read_view_mode()=='simple'
window.menu_buttons['generate'].clicked()
assert window.pages.get_visible_child_name()=='editor' and window.export.get_visible()
assert window.sidebar.get_parent()==window.editor_overlay
assert window.gl.get_parent()==window.stack
assert window.version_label.get_mapped()
assert not window.version_label.get_style_context().has_class('menu-home')
assert window.stage_key=='anatomy'
assert window.sidebar_stack.get_visible_child_name()=='anatomy'
assert not window.options.get_visible()
from types import SimpleNamespace
while Gtk.events_pending():
    Gtk.main_iteration_do(False)
viewport_height=window.editor_overlay.get_allocated_height()
default=window.place_sidebar(window.editor_overlay)
assert default[2]==round(.9*viewport_height)
assert all(widget.get_mapped() for widget in (window.sidebar_header,window.sidebar_top,window.sidebar_bottom))
press=SimpleNamespace(button=1,x_root=100,y_root=100)
for widget,action,dx,dy in ((window.sidebar_header,'move',25,12),
                           (window.sidebar_top,'top',0,-12),
                           (window.sidebar_bottom,'bottom',0,-30)):
    assert window.begin_sidebar_drag(widget,press,action)
    assert window.drag_sidebar(widget,SimpleNamespace(x_root=100+dx,y_root=100+dy))
    assert window.end_sidebar_drag(widget,press)
assert window.load_sidebar_geometry()!=default
x,y=window.sidebar_move.translate_coordinates(window.sidebar_header,0,0)
assert window.begin_sidebar_drag(window.sidebar_header,SimpleNamespace(button=3,x=x+1,y=y+1),'move')
assert window.load_sidebar_geometry() is None
assert window.place_sidebar(window.editor_overlay)==default
window.sex_buttons['female'].set_active(True)
assert window.config.height==162 and window.options.get_visible()
assert list(window.scales)==['bmi','fullness','skin_stretch','height','muscle']
assert not any(button.get_sensitive() for button in window.stage_arrows)
while Gtk.events_pending():
    Gtk.main_iteration_do(False)
assert window.place_sidebar(window.editor_overlay)==default
scroll=window.sidebar_scroll
adjustment=scroll.get_vadjustment()
page=adjustment.get_page_size()
_,natural=window.stage_contents["anatomy"].get_preferred_height()
assert 0<page and adjustment.get_upper()<=max(page,natural)+2, (page,adjustment.get_upper(),natural)
for control in (window.scales['height'],window.scales['bmi'],window.defaults):
    assert control.get_mapped() and control.get_allocated_height()>1
window.sidebar_geometry=(55,25,340)
geometry=window.place_sidebar(window.editor_overlay)
assert geometry==(55,25,340)
window.write_preferences(sidebar_geometry=list(geometry))
assert window.load_sidebar_geometry()==geometry
assert window.read_view_mode()=='simple'
from types import SimpleNamespace
press=SimpleNamespace(button=1,x_root=100,y_root=100)
assert window.begin_sidebar_drag(None,press,'move')
assert window.drag_sidebar(None,SimpleNamespace(x_root=125,y_root=112))
assert window.end_sidebar_drag(None,press)
assert window.load_sidebar_geometry()==(80,37,340)
assert window.begin_sidebar_drag(None,press,'top')
assert window.drag_sidebar(None,SimpleNamespace(x_root=100,y_root=80))
assert window.end_sidebar_drag(None,press)
assert window.load_sidebar_geometry()==(80,17,360)
assert window.begin_sidebar_drag(None,press,'bottom')
assert window.drag_sidebar(None,SimpleNamespace(x_root=100,y_root=120))
assert window.end_sidebar_drag(None,press)
assert window.load_sidebar_geometry()==(80,17,380)
for control in window.scales.values():
    for direction in (Gdk.ScrollDirection.UP,Gdk.ScrollDirection.DOWN):
        wheel=Gdk.Event.new(Gdk.EventType.SCROLL)
        wheel.direction=direction
        wheel.window=control.get_window()
        settings=window.config
        assert control.emit('scroll-event',wheel)
        assert window.config==settings
assert not window.defaults.get_sensitive()
adjustment.set_value(adjustment.get_upper()-page)
before=adjustment.get_value()
placement=window.place_sidebar(window.editor_overlay)
window.update_value('height',164)
while Gtk.events_pending():
    Gtk.main_iteration_do(False)
assert adjustment.get_value()==before, (before,adjustment.get_value())
assert window.place_sidebar(window.editor_overlay)==placement
window.open_distribution('bone')
assert window.sidebar_stack.get_visible_child_name()=='bone-distribution'
bones=bone_allocation(BONE_DEFAULT,2,260)
window.change_distribution('bone_distribution',bones)
assert sum(bones[:6])==1000 and window.config.bone_distribution==BONE_DEFAULT
window.close_distribution(True)
assert window.config.bone_distribution==bones
window.defaults.clicked()
window.open_distribution('fat')
assert window.sidebar_stack.get_visible_child_name()=='fat-distribution'
assert window.profile_icon.get_visible()
window.step_profile(1)
window.step_profile(1)
assert window.distribution_config.profile==2 and window.config.profile==0
assert window.profile_name.get_text()=='Bell'
window.close_distribution(False)
assert window.config.profile==0
window.open_distribution('fat')
original=window.config
after=reallocate(original.fat_distribution,2,310)
window.change_distribution('fat_distribution',after)
assert sum(after)==1000 and window.distribution_config.cup==original.cup
assert masses(window.distribution_config)==masses(original)
window.close_distribution(True)
assert window.config.fat_distribution==after
window.open_distribution('muscle')
muscle=reallocate(MUSCLE_DEFAULT,4,155)
window.change_distribution('muscle_distribution',muscle)
assert sum(muscle)==1000 and masses(window.distribution_config)==masses(window.config)
window.scales['muscle'].set_value(106)
assert window.distribution_config.muscle==106 and window.config.muscle==100
window.close_distribution(True)
assert window.config.muscle_distribution==muscle and window.config.muscle==106
window.defaults.clicked()
assert window.config==window.default_config() and not window.defaults.get_sensitive()
assert window.bmi_label.get_text()=='25'
assert window.model is None and len(window.view.layers)==1
skeleton_bounds=np.ptp(window.view.layers[0][0][0][:,2])
window.update_value('height',170)
assert np.ptp(window.view.layers[0][0][0][:,2])>skeleton_bounds
window.defaults.clicked()
assert window.height_readout.get_text()=='162cm'
window.unit_buttons['imperial'].set_active(True)
assert window.height_readout.get_text()=='5ft 4in' and window.config.height==162
window.scales['height'].set_value(183)
assert window.height_readout.get_text()=='6ft 0in'
window.unit_buttons['cm'].set_active(True)
assert window.height_readout.get_text()=='183cm'
window.sex_buttons['male'].set_active(True)
assert window.config.sex=='male' and not window.female.get_visible()
window.sex_buttons['female'].set_active(True)
window.config=replace(window.config,cup=5,height=163)
window.refresh()
assert window.max_cup(window.config)==13
assert window.max_cup(replace(window.config,bmi=29))<25
assert window.max_cup(replace(window.config,bmi=30))==25
window.open_distribution('fat')
window.scales['fullness'].set_value(180)
assert window.max_cup(window.distribution_config)<13
window.scales['fullness'].set_value(100)
window.scales['skin_stretch'].set_value(150)
window.close_distribution(True)
assert window.config.skin_stretch==150
window.scales['height'].grab_focus()
def camera_key(value):
    event=Gdk.Event.new(Gdk.EventType.KEY_PRESS)
    event.keyval=value
    event.window=window.get_window()
    assert window.emit('key-press-event',event)
camera_key(Gdk.KEY_Up)
assert window.view.orbit.vertical_offset>0
assert window.config.cup==5
window.scales['height'].grab_focus()
camera_key(Gdk.KEY_Down)
assert abs(window.view.orbit.vertical_offset)<1e-9
assert window.config.height==163
while Gtk.events_pending():
    Gtk.main_iteration_do(False)
assert window.gl.get_allocated_height()>100
orbit=window.view.orbit
yaw,pitch=orbit.yaw,orbit.pitch
press=Gdk.Event.new(Gdk.EventType.BUTTON_PRESS)
press.button=1
press.x,press.y=80,90
move=Gdk.Event.new(Gdk.EventType.MOTION_NOTIFY)
move.state=Gdk.ModifierType.SHIFT_MASK | Gdk.ModifierType.BUTTON1_MASK
move.x,move.y=98,78
window.gl.emit('button-press-event',press)
window.gl.emit('motion-notify-event',move)
assert orbit.vertical_offset<0 and (orbit.yaw,orbit.pitch)==(yaw,pitch)
release=Gdk.Event.new(Gdk.EventType.BUTTON_RELEASE)
release.button=1
window.gl.emit('button-release-event',release)
assert window.drag is None
camera_key(Gdk.KEY_Up)
saved_offset=window.view.orbit.vertical_offset
window.start_build()
assert window.view.orbit.vertical_offset==saved_offset, (window.view.orbit.vertical_offset,saved_offset)
destination=Path(sys.argv[1]).resolve()
def tick():
    global phase
    if window.busy or window.job:
        return True
    assert window.model is not None, window.status.get_text()
    if phase==0:
        assert not window.opengl_error,window.status.get_text()
        assert window.hair_panel.get_children()==[window.hair_picker,window.hair_colour_picker]
        assert window.stage_key=='skin' and window.sidebar_stack.get_visible_child_name()=='skin'
        assert window.stage_available=={'anatomy','hair','skin','eyes','poses'}
        assert window.model.skin.shape==(len(window.model[0]),4)
        regular=window.model.material_coordinates[:,2]==0
        special=window.model.material_coordinates[:,2]==1
        assert np.ptp(window.model.skin[regular,0])<1e-6 and window.view.skin is window.model.skin
        assert np.any(special)
        assert np.allclose(window.model.skin[special,:3],(1-np.array(window.chosen_colour()))**2.2)
        assert None not in window.eye_buttons and window.eye_buttons[window.eye_choice].get_active()
        assert window.eye_image is window.model.initial_eye_atlas and window.view.eye_atlas is window.eye_image
        assert window.groom is None and not window.hair_colour_picker.get_sensitive()
        tone=window.chosen_colour()
        window.all_colours.set_active(True)
        assert np.allclose(tone,window.chosen_colour())
        window.tone.set_value(190)
        assert np.ptp(window.chosen_colour())>.1
        window.all_colours.set_active(False)
        assert np.allclose(window.chosen_colour(),tone)
        window.freckles_enabled.set_active(True)
        assert window.freckles.get_sensitive() and np.allclose(window.skin_rest[:,3],.24)
        window.freckles.set_value(100)
        assert np.allclose(window.skin_rest[:,3],1.)
        assert window.view.skin_detail is not None
        window.reset_features(None)
        assert np.ptp(window.model.skin[regular,0])<1e-6 and not window.skin_rest[:,3].any()
        window.paint_buttons['mole'].set_active(True)
        width,height=window.gl.get_allocated_width(),window.gl.get_allocated_height()
        view,projection=window.view.orbit.matrices(width,height)
        vertices=window.motion_vertices
        point=vertices[np.argmin(np.linalg.norm(vertices-np.array((0,-.15,1.44)),axis=1))]
        p=projection@view@np.r_[point,1.]
        pixel=(width*(p[0]/p[3]+1)/2,height*(1-p[1]/p[3])/2)
        event=SimpleNamespace(x=pixel[0],y=pixel[1],button=1)
        assert window.paint_at(window.gl,event)
        assert len(window.skin_stamps)==1
        window.paint_buttons['freckles'].set_active(True)
        assert window.paint_at(window.gl,event)
        assert window.skin_rest[:,3].max()>.15
        assert window.skin_rest[:,3].min()==0
        window.brush_pointer=(window.gl,*pixel)
        window.refresh_brush()
        assert window.view.brush.shape==(96,3)
        window.mouse_scroll(window.gl,SimpleNamespace(direction=Gdk.ScrollDirection.DOWN,
                           state=Gdk.ModifierType.CONTROL_MASK,x=pixel[0],y=pixel[1]))
        assert window.brush_size==11
        window.paint_buttons[None].set_active(True)
        assert window.view.brush is None and window.brush_size==10
        window.start_skin()
        phase=10
    elif phase==10:
        if window.skin_job is not None:
            return True
        assert window.skin_generated and window.skin_detail.shape==(1024,1024,4)
        assert np.ptp(window.model.skin[:,0])>.02
        window.cycle_stage(1)
        assert window.stage_key=='hair'
        assert np.all(window.skin_rest[window.model.material_coordinates[:,2]>0,3]==0)
        window.cycle_stage(1)
        assert window.stage_key=='eyes' and window.stage_titles['eyes']=='Stage 4: Eyes'
        window.eye_buttons['blue'].set_active(True)
        window.eye_custom.set_active(True)
        window.eye_hue.set_value(295)
        window.eye_saturation.set_value(95)
        window.eye_value.set_value(90)
        assert window.eye_image[64,39,0]>150
        window.eye_custom.set_active(False)
        assert window.eye_image.shape==(128,128,4) and not window.eye_generated
        window.start_eyes(None)
        phase=11
    elif phase==11:
        if window.eye_job is not None:
            return True
        assert window.eye_generated and window.eye_image.shape==(512,512,4)
        window.cycle_stage(1)
        assert window.stage_key=='poses' and window.stage_titles['poses']=='Stage 7: Poses'
        window.open_settings(window.viewport_settings)
        assert window.settings_popover.get_relative_to() is window.viewport_settings
        window.settings_popover.popdown()
        window.show_stage_panel('hair')
        window.set_view_mode('path')
        phase=12
    elif phase==12 and window.preview_job is None:
        assert window.stack.get_visible_child_name()=='preview'
        window.open_hairstyles()
        assert len(window.hair_buttons)==21 and window.hair_buttons[None].get_active()
        assert not any(button.get_sensitive() for button in window.stage_arrows)
        tooltip=window.hair_buttons['bob'].get_tooltip_text()
        assert 'Hairstyle version: 2' in tooltip and 'Tags:' in tooltip and 'Adjustable:' in tooltip
        assert window.groom is None and window.view.scalp is None
        window.hair_filter.set_text('woven')
        assert set(window.hair_buttons)=={'braid','side_braid'}
        window.close_hairstyles(False)
        window.open_hairstyles()
        assert not window.hair_filter.get_text() and len(window.hair_buttons)==21
        assert not window.hair_growth.facial.any()
        window.hair_buttons['bob'].set_active(True)
        assert window.hair_preview_active and window.hair_job is None and window.groom is None
        assert window.stack.get_visible_child_name()=='gl' and window.view.finish is None
        assert window.view.layers[1][2]==.53 and np.allclose(window.view.layers[1][1],window.hair_colour)
        assert window.view_mode=='path'
        window.close_hairstyles(False)
        assert not window.hair_preview_active and window.groom is None
        window.open_hairstyles()
        window.hair_buttons['pony'].set_active(True)
        assert window.hair_job is None
        window.close_hairstyles(True)
        assert window.hair_job is not None and window.hair_preview_active
        phase=7
    elif phase==7:
        if window.hair_job is not None or window.preview_job is not None:
            return True
        assert window.groom.style=='pony' and window.groom.finish is not None
        assert window.hair_colour_picker.get_sensitive()
        assert window.stack.get_visible_child_name()=='preview'
        assert len(window.hair_layers)==2 and window.hair_layers[1][-1]<1
        assert window.view.scalp is window.groom.finish.scalp
        assert window.view.scalp.image[:,:,3].min()==255
        window.set_view_mode('simple')
        reference=window.groom
        drag=SimpleNamespace(button=3,x=300,y=200,x_root=300,y_root=200)
        assert not window.mouse_down(window.gl,drag)
        assert window.hair_adjustment is None
        window.open_hairstyles()
        assert next(iter(window.hair_buttons))=='pony'
        tile=window.hair_buttons['pony']
        assert window.hair_tile_press(tile,drag,'pony')
        window.hair_adjust_move(tile,SimpleNamespace(x_root=336))
        window.draw_hair_adjustment()
        assert window.view.finish is None and np.allclose(window.view.layers[1][1],window.hair_colour)
        assert window.hair_adjust_release(tile,drag) and window.hair_job is None
        assert window.groom is reference and window.hair_draft_value==83
        window.close_hairstyles(True)
        phase=9
    elif phase==9:
        if window.hair_job is not None:
            return True
        assert window.groom.value==83 and window.view.finish is window.groom.finish
        assert window.read_preferences()['hair_properties'][window.groom.definition.id]==83
        original=window.hair_colour
        window.open_hair_colour()
        assert window.hair_colour_menu and window.sidebar_stack.get_visible_child_name()=='hair-colour'
        window.hair_custom.set_active(True)
        window.hair_tone.set_value(220)
        window.hair_saturation.set_value(90)
        window.hair_value.set_value(85)
        assert window.hair_preview_active and window.hair_job is None
        assert window.view.layers[1][2]==.53 and window.view.layers[1][1][2]>window.view.layers[1][1][0]
        window.close_hair_colour(False)
        assert window.hair_colour==original and not window.hair_preview_active
        window.open_hair_colour()
        window.hair_tone.set_value(6.8 if window.hair_tone.get_value()<5 else 1.0)
        assert window.hair_preview_active
        window.close_hair_colour(True)
        assert window.hair_job is not None
        phase=13
    elif phase==13:
        if window.hair_job is not None:
            return True
        assert window.groom.finish is not None and not window.hair_preview_active
        assert window.hair_colour_state==window.selected_hair_colour_state()
        passes.clear()
        quick.clear()
        phase=1
        window.start_blender('export',destination)
    elif phase==1:
        assert destination.is_file()
        phase=2
        window.set_view_mode('path')
    elif phase==2 and window.preview_job is None:
        assert window.stack.get_visible_child_name()=='preview',window.status.get_text()
        assert passes==[1,4],passes
        assert quick, 'The immediate blurred viewport frame was not displayed'
        window.motion_buttons['female_walk'].set_active(True)
        assert window.motion_job is not None and 0<window.progress.get_fraction()<1
        assert window.view_mode=='path'
        assert window.stack.get_visible_child_name()=='gl'
        phase=3
    elif phase==3:
        if window.motion_job is not None or window.motion_clock is None:
            return True
        assert window.motion_clip is not None and window.motion_timer is not None
        assert window.job is None and window.preview_job is None
        assert not np.array_equal(window.model[0],window.motion_vertices)
        assert window.hair_layers and window.motion_hair
        window.motion_buttons['female_run'].set_active(True)
        assert window.motion_job is not None and window.stack.get_visible_child_name()=='gl'
        phase=8
    elif phase==8:
        if window.motion_job is not None or window.motion_clock is None:
            return True
        assert window.motion_clip is not None
        assert window.motion_timer is not None and np.isfinite(window.motion_vertices).all()
        assert window.hair_layers and window.motion_hair
        window.motion_buttons['hips'].set_active(True)
        assert window.motion_timer is None and window.preview_job is not None
        phase=4
    elif phase==4 and window.preview_job is None:
        assert window.stack.get_visible_child_name()=='preview'
        window.set_view_mode('simple')
        assert window.stack.get_visible_child_name()=='gl'
        window.set_view_mode('path')
        window.sex_buttons['male'].set_active(True)
        assert window.view_mode=='path'
        window.start_build()
        assert window.model is None and len(window.view.layers)==1
        assert window.view.orbit.vertical_offset==saved_offset, (window.view.orbit.vertical_offset,saved_offset)
        phase=5
    elif phase==5:
        assert window.model_config.sex=='male' and window.stage_key=='skin'
        window.show_stage_panel('hair')
        window.open_hairstyles()
        assert len(window.hair_buttons)==6 and window.hair_growth.facial.any()
        assert window.model.skin.shape==(len(window.model[0]),4)
        assert window.groom is None and window.hair_buttons[None].get_active()
        assert window.view.orbit.vertical_offset==saved_offset, (window.view.orbit.vertical_offset,saved_offset)
        phase=6
        print('Stages, natural and custom eyes, deferred hairstyles and colour, cached walk/run and hair motion, Cycles and Blender export passed',flush=True)
        window.destroy()
        return False
    return True
def guarded():
    try:
        return tick()
    except Exception as error:
        import traceback
        traceback.print_exc()
        failures.append(error)
        window.destroy()
        return False
GLib.timeout_add(500,guarded)
GLib.timeout_add_seconds(280,lambda:(print('TIMEOUT',phase,window.status.get_text(),flush=True),window.destroy(),False)[-1])
Gtk.main()
if failures or phase!=6:
    sys.exit(1)
