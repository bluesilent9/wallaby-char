"""OpenGL 3.3 orbit viewport with lit, indexed triangle meshes."""
import ctypes as C
import numpy as np

lib=C.CDLL('libGL.so.1')
U=C.c_uint; I=C.c_int; F=C.c_float; P=C.c_void_p

def function(name, result, *arguments):
    fn=getattr(lib,'gl'+name)
    fn.argtypes=arguments; fn.restype=result
    return fn

CreateShader=function('CreateShader',U,U)
ShaderSource=function('ShaderSource',None,U,I,C.POINTER(C.c_char_p),P)
CompileShader=function('CompileShader',None,U)
GetShaderiv=function('GetShaderiv',None,U,U,C.POINTER(I))
GetShaderInfoLog=function('GetShaderInfoLog',None,U,I,P,P)
CreateProgram=function('CreateProgram',U)
AttachShader=function('AttachShader',None,U,U)
LinkProgram=function('LinkProgram',None,U)
GetProgramiv=function('GetProgramiv',None,U,U,C.POINTER(I))
DeleteShader=function('DeleteShader',None,U)
UseProgram=function('UseProgram',None,U)
GenVertexArrays=function('GenVertexArrays',None,I,C.POINTER(U))
BindVertexArray=function('BindVertexArray',None,U)
DeleteVertexArrays=function('DeleteVertexArrays',None,I,C.POINTER(U))
GenBuffers=function('GenBuffers',None,I,C.POINTER(U))
BindBuffer=function('BindBuffer',None,U,U)
DeleteBuffers=function('DeleteBuffers',None,I,C.POINTER(U))
BufferData=function('BufferData',None,U,C.c_ssize_t,P,U)
EnableVertexAttribArray=function('EnableVertexAttribArray',None,U)
VertexAttribPointer=function('VertexAttribPointer',None,U,I,U,C.c_ubyte,I,P)
Enable=function('Enable',None,U)
Disable=function('Disable',None,U)
ClearColor=function('ClearColor',None,F,F,F,F)
Clear=function('Clear',None,U)
BlendFunc=function('BlendFunc',None,U,U)
DepthMask=function('DepthMask',None,C.c_ubyte)
CullFace=function('CullFace',None,U)
Location=function('GetUniformLocation',I,U,C.c_char_p)
UniformMatrix4fv=function('UniformMatrix4fv',None,I,I,C.c_ubyte,P)
Uniform4f=function('Uniform4f',None,I,F,F,F,F)
Uniform1i=function('Uniform1i',None,I,I)
Uniform3f=function('Uniform3f',None,I,F,F,F)
ActiveTexture=function('ActiveTexture',None,U)
GenTextures=function('GenTextures',None,I,C.POINTER(U))
BindTexture=function('BindTexture',None,U,U)
TexImage2D=function('TexImage2D',None,U,I,I,I,I,I,U,U,P)
TexParameteri=function('TexParameteri',None,U,U,I)
DrawElements=function('DrawElements',None,U,I,U,P)
DrawArrays=function('DrawArrays',None,U,I,I)
ReadPixels=function('ReadPixels',None,I,I,I,I,U,U,P)

VERTEX=b'''#version 330
layout(location=0) in vec3 point;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 texcoord;
layout(location=3) in vec4 skinRGBA;
layout(location=4) in vec3 scalpUV;
layout(location=5) in vec4 restPosition;
layout(location=6) in vec3 materialCoordinate;
uniform mat4 projection, view;
out vec3 n;
out vec2 uv;
out vec4 skinSample;
out vec3 scalpSample;
out vec4 restSample;
out vec3 materialSample;
void main(){
    gl_Position=projection*view*vec4(point,1);
    n=mat3(view)*normal;
    uv=texcoord;
    skinSample=skinRGBA;
    scalpSample=scalpUV;
    restSample=restPosition;
    materialSample=materialCoordinate;
}'''
FRAGMENT=b'''#version 330
in vec3 n;
in vec2 uv;
in vec4 skinSample;
in vec3 scalpSample;
in vec4 restSample;
in vec3 materialSample;
uniform bool skin;
uniform bool detailed;
uniform bool hasFreckles;
uniform bool hasEyes;
uniform sampler2D eyeAtlas;
uniform bool brush;
uniform sampler2D skinDetail;
uniform sampler2D groomAtlas;
uniform sampler2D scalpAtlas;
uniform bool hasScalp;
uniform vec3 scalpColour;
uniform bool groom;
uniform vec4 color;
out vec4 pixel;
void main(){
    if (brush) { pixel=vec4(1); return; }
    vec3 N=normalize(n);
    vec3 key=normalize(vec3(-.52,.70,.72));
    vec3 fill=normalize(vec3(.65,.12,.40));
    float light=.37 + .53*max(dot(N,key),0.) + .21*max(dot(N,fill),0.);
    float rim=.12*pow(max(1.-abs(N.z),0.),2.);
    vec3 halfvec=normalize(key+vec3(0,0,1));
    vec3 sheen=vec3(.20)*pow(max(dot(N,halfvec),0.),34.);
    if (groom) {
        vec4 baked=texture(groomAtlas,uv);
        if (baked.a < .52) discard;
        // Fibre-pigment variation and a softer, warmer hair highlight.
        float rough=mix(46.,13.,baked.g);
        vec3 sheenTint=mix(vec3(.9,.80,.67),color.rgb,.55);
        sheen=sheenTint*.22*pow(max(dot(N,halfvec),0.),rough);
        pixel=vec4(color.rgb*baked.r*(light+rim)+sheen,color.a);
    } else if (skin) {
        vec3 albedo=pow(max(skinSample.rgb,vec3(0)),vec3(1./2.2));
        float roughness=skinSample.a;
        float reflection=.07;
        if (detailed && materialSample.z < .5) {
            vec3 p=restSample.xyz*34.;
            vec3 micro=(texture(skinDetail,p.xy).rgb+
                        texture(skinDetail,p.yz).rgb+
                        texture(skinDetail,p.zx).rgb)/3.;
            albedo*=.96+.08*micro.r;
            roughness+=.12*(micro.g-.5);
            reflection*=.80+.40*micro.b;
        }
        if (hasEyes && materialSample.z > 1.5) {
            albedo=texture(eyeAtlas,clamp(materialSample.xy,0.,1.)).rgb;
            roughness=.20; reflection=.12;
        }
        if (hasFreckles) {
            vec3 q=restSample.xyz*4.;
            vec3 restNormal=abs(normalize(cross(dFdx(restSample.xyz),dFdy(restSample.xyz))));
            vec3 blend=pow(restNormal,vec3(6.));
            blend/=max(dot(blend,vec3(1.)),.0001);
            float speckle=dot(blend,vec3(texture(skinDetail,q.yz).a,
                texture(skinDetail,q.zx).a,texture(skinDetail,q.xy).a));
            float coverage=clamp(restSample.w,0.,1.);
            float spot=smoothstep(1.-max(coverage,.0001)*.92,1.,speckle)*sqrt(coverage);
            albedo*=1.-spot*vec3(.43,.60,.69);
        }
        if (hasScalp && scalpSample.z > 0.) {
            vec4 roots=texture(scalpAtlas,scalpSample.xy);
            float coverage=roots.a*scalpSample.z;
            albedo*=1.+(roots.b-.5)*.12*scalpSample.z;
            albedo=mix(albedo,scalpColour*roots.r,coverage);
            roughness=mix(roughness,.49+.12*(roots.b-.5),scalpSample.z);
            roughness=mix(roughness,roots.g,coverage);
            reflection=mix(reflection,.022,coverage);
        }
        float exponent=mix(58.,17.,roughness);
        pixel=vec4(albedo*(light+rim)+reflection*pow(max(dot(N,halfvec),0.),exponent),color.a);
    } else {
        pixel=vec4(color.rgb*(light+rim)+sheen,color.a);
    }
}'''

def shader(kind, source):
    result=CreateShader(kind)
    ShaderSource(result,1,C.byref(C.c_char_p(source)),None)
    CompileShader(result)
    status=I()
    GetShaderiv(result,0x8B81,C.byref(status))
    if not status.value:
        message=C.create_string_buffer(4096)
        GetShaderInfoLog(result,len(message),None,message)
        raise RuntimeError(message.value.decode())
    return result

def normalised(v):
    return v/max(np.linalg.norm(v),1e-8)

class Orbit:
    def __init__(self):
        self.yaw=.28
        self.pitch=.10
        self.zoom=3.35
        self.height=1.62
        self.vertical_offset=0.

    def target_and_eye(self):
        target=np.array((0.,-.012,self.height*.51+self.vertical_offset))
        axis=np.array((np.sin(self.yaw)*np.cos(self.pitch),
                       -np.cos(self.yaw)*np.cos(self.pitch),np.sin(self.pitch)))
        return target,target + axis*self.zoom*self.height/1.62

    def matrices(self, width, height):
        target,eye=self.target_and_eye()
        back=normalised(eye-target)
        right=normalised(np.cross((0,0,1),back))
        up=np.cross(back,right)
        view=np.eye(4,dtype='f4')
        view[:3,:3]=np.stack((right,up,back))
        view[:3,3]=-view[:3,:3]@eye
        # Hold the vertical field of view as the window changes.
        aspect=width/max(height,1)
        f=1/np.tan(np.radians(36.)/2)
        near=.03; far=32.
        projection=np.array(((f/aspect,0,0,0),(0,f,0,0),(0,0,(far+near)/(near-far),2*far*near/(near-far)),(0,0,-1,0)),dtype='f4')
        return view,projection

def vertex_data(vertices,faces):
    triangles=vertices[faces]
    area=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals=np.column_stack([
        np.bincount(faces.ravel(),weights=np.repeat(component,3),minlength=len(vertices))
        for component in area.T
    ])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
    packed=np.empty((len(vertices),6),dtype='f4')
    packed[:,:3]=vertices
    packed[:,3:]=normals
    return packed


class Viewport:
    def __init__(self):
        self.orbit=Orbit()
        self.layers=[]
        self.uploaded=[]
        self.uploaded_faces=[]
        self.dirty=True
        self.motion_data=None
        self.program=0
        self.finish=None
        self.uploaded_finish=None
        self.atlas_texture=U()
        self.scalp_texture=U()
        self.scalp=None
        self.scalp_colour=(.255,.144,.090)
        self.uploaded_scalp=None
        self.skin=None
        self.uploaded_skin=None
        self.uploaded_rest=None
        self.skin_rest=None
        self.skin_detail=None
        self.uploaded_detail=None
        self.detail_texture=U()
        self.skin_fine=False
        self.eye_coordinates=None
        self.eye_atlas=None
        self.uploaded_eye_coordinates=None
        self.uploaded_eye_atlas=None
        self.eye_texture=U()
        self.brush=None
        self.brush_vao=U()
        self.brush_buffer=U()

    def set_skin(self, texture, rest=None, detail=None, fine=True):
        self.skin_fine=fine
        if texture is not self.skin or rest is not self.skin_rest or detail is not self.skin_detail:
            self.skin=texture
            self.skin_rest=rest
            self.skin_detail=detail
            self.dirty=True

    def set_eyes(self,coordinates=None,atlas=None):
        if coordinates is not self.eye_coordinates or atlas is not self.eye_atlas:
            self.eye_coordinates=coordinates
            self.eye_atlas=atlas
            self.dirty=True

    def set_scalp(self,scalp,colour):
        self.scalp_colour=colour
        if scalp is not self.scalp:
            self.scalp=scalp
            self.dirty=True

    def set_finish(self, finish):
        if finish is not self.finish:
            self.finish=finish
            self.dirty=True

    def _load(self):
        self.program=CreateProgram()
        for kind,source in ((0x8B31,VERTEX),(0x8B30,FRAGMENT)):
            stage=shader(kind,source)
            AttachShader(self.program,stage)
            DeleteShader(stage)
        LinkProgram(self.program)
        status=I()
        GetProgramiv(self.program,0x8B82,C.byref(status))
        if not status.value:
            raise RuntimeError('OpenGL could not link the viewport shaders.')

    def update_layers(self, layers):
        self.layers=layers
        self.set_finish(None)
        self.motion_data=None
        self.dirty=True

    def update_motion(self,data,faces,extra_layers=(),packed_extra=()):
        self.layers=[((data[:,:3],faces),(.60,.68,.76),1.),*extra_layers]
        self.motion_data=(data,*packed_extra)
        self.dirty=True

    def _upload(self):
        meshes=[mesh[1] for mesh,_,_ in self.layers]
        same=len(meshes)==len(self.uploaded_faces) and all(
            current is previous for current,previous in zip(meshes,self.uploaded_faces))
        same= same and self.uploaded_finish is self.finish and self.uploaded_skin is self.skin and self.uploaded_rest is self.skin_rest
        previous_coordinates=None if self.uploaded_scalp is None else self.uploaded_scalp.coordinates
        coordinates=None if self.scalp is None else self.scalp.coordinates
        same= same and coordinates is previous_coordinates
        same=same and self.uploaded_eye_coordinates is self.eye_coordinates
        self.uploaded_eye_coordinates=self.eye_coordinates
        if self.eye_atlas is not None and self.uploaded_eye_atlas is not self.eye_atlas:
            self.upload_texture(self.eye_texture,self.eye_atlas)
        self.uploaded_eye_atlas=self.eye_atlas
        self.uploaded_skin=self.skin
        self.uploaded_rest=self.skin_rest
        if self.skin_detail is not None and self.uploaded_detail is not self.skin_detail:
            self.upload_texture(self.detail_texture,self.skin_detail)
            TexParameteri(0x0DE1,0x2802,0x2901)
            TexParameteri(0x0DE1,0x2803,0x2901)
        self.uploaded_detail=self.skin_detail
        if self.finish is not None and self.uploaded_finish is not self.finish:
            self.upload_texture(self.atlas_texture,self.finish.atlas)
        if self.scalp is not None and self.uploaded_scalp is not self.scalp:
            self.upload_texture(self.scalp_texture,self.scalp.image)
        self.uploaded_finish=self.finish
        self.uploaded_scalp=self.scalp
        if not same:
            for vao,buffers,*_ in self.uploaded:
                DeleteBuffers(6,buffers)
                DeleteVertexArrays(1,C.byref(vao))
        previous=self.uploaded
        self.uploaded=[]
        self.uploaded_faces=meshes
        for i,((vertices,faces),rgb,alpha) in enumerate(self.layers):
            data=(self.motion_data[i] if self.motion_data is not None and i<len(self.motion_data)
                  else vertex_data(vertices,faces))
            usage=0x88E0 if self.motion_data is not None else 0x88E8
            if same:
                vao,buffers,count=previous[i]
                BindVertexArray(vao)
                BindBuffer(0x8892,buffers[0])
                BufferData(0x8892,data.nbytes,data.ctypes.data,usage)
            else:
                elements=np.ascontiguousarray(faces,dtype='u4')
                count=elements.size
                vao=U()
                buffers=(U*6)()
                GenVertexArrays(1,C.byref(vao))
                BindVertexArray(vao)
                GenBuffers(6,buffers)
                BindBuffer(0x8892,buffers[0])
                BufferData(0x8892,data.nbytes,data.ctypes.data,usage)
                BindBuffer(0x8893,buffers[1])
                BufferData(0x8893,elements.nbytes,elements.ctypes.data,0x88E4)
                for attribute in range(2):
                    EnableVertexAttribArray(attribute)
                    VertexAttribPointer(attribute,3,0x1406,0,24,attribute*12)
                if i==0 and self.skin is not None and len(self.skin)==len(vertices):
                    BindBuffer(0x8892,buffers[3])
                    BufferData(0x8892,self.skin.nbytes,self.skin.ctypes.data,0x88E4)
                    EnableVertexAttribArray(3)
                    VertexAttribPointer(3,4,0x1406,0,16,None)
                if i==0 and self.skin_rest is not None and len(self.skin_rest)==len(vertices):
                    rest=np.ascontiguousarray(self.skin_rest,dtype='f4')
                    BindBuffer(0x8892,buffers[4])
                    BufferData(0x8892,rest.nbytes,rest.ctypes.data,0x88E4)
                    EnableVertexAttribArray(5)
                    VertexAttribPointer(5,rest.shape[1],0x1406,0,rest.shape[1]*4,None)
                if i==0 and self.eye_coordinates is not None and len(self.eye_coordinates)==len(vertices):
                    BindBuffer(0x8892,buffers[5])
                    BufferData(0x8892,self.eye_coordinates.nbytes,self.eye_coordinates.ctypes.data,0x88E4)
                    EnableVertexAttribArray(6)
                    VertexAttribPointer(6,3,0x1406,0,12,None)
                if i==0 and coordinates is not None and len(coordinates)==len(vertices):
                    BindBuffer(0x8892,buffers[2])
                    BufferData(0x8892,coordinates.nbytes,coordinates.ctypes.data,0x88E4)
                    EnableVertexAttribArray(4)
                    VertexAttribPointer(4,3,0x1406,0,12,None)
                if self.finish is not None and faces is self.finish.faces:
                    uv=self.finish.uv
                    BindBuffer(0x8892,buffers[2])
                    BufferData(0x8892,uv.nbytes,uv.ctypes.data,0x88E4)
                    EnableVertexAttribArray(2)
                    VertexAttribPointer(2,2,0x1406,0,8,None)
            self.uploaded.append((vao,buffers,count))
        self.dirty=False

    @staticmethod
    def upload_texture(handle,atlas):
        ActiveTexture(0x84C0)
        if not handle.value:
            GenTextures(1,C.byref(handle))
        BindTexture(0x0DE1,handle)
        TexParameteri(0x0DE1,0x2801,0x2601)
        TexParameteri(0x0DE1,0x2800,0x2601)
        TexParameteri(0x0DE1,0x2802,0x812F)
        TexParameteri(0x0DE1,0x2803,0x812F)
        TexImage2D(0x0DE1,0,0x8058,atlas.shape[1],atlas.shape[0],0,
                   0x1908,0x1401,atlas.ctypes.data)

    @staticmethod
    def snapshot(width,height):
        pixels=np.empty((height,width,4),dtype='u1')
        ReadPixels(0,0,width,height,0x1908,0x1401,pixels.ctypes.data)
        return pixels[::-1].tobytes()

    def draw(self,width,height):
        if not self.program:
            self._load()
        if self.dirty:
            self._upload()
        ViewportGL(0,0,width,height)
        ClearColor(.075,.093,.122,1.)
        Clear(0x4000|0x0100)
        Enable(0x0B71)
        UseProgram(self.program)
        view,projection=self.orbit.matrices(width,height)
        for name,matrix in ((b'view',view),(b'projection',projection)):
            value=np.ascontiguousarray(matrix.T)
            UniformMatrix4fv(Location(self.program,name),1,0,value.ctypes.data)
        ActiveTexture(0x84C0)
        BindTexture(0x0DE1,self.atlas_texture)
        Uniform1i(Location(self.program,b'groomAtlas'),0)
        ActiveTexture(0x84C1)
        BindTexture(0x0DE1,self.scalp_texture)
        Uniform1i(Location(self.program,b'scalpAtlas'),1)
        Uniform3f(Location(self.program,b'scalpColour'),*self.scalp_colour)
        ActiveTexture(0x84C2)
        BindTexture(0x0DE1,self.detail_texture)
        Uniform1i(Location(self.program,b'skinDetail'),2)
        ActiveTexture(0x84C3)
        BindTexture(0x0DE1,self.eye_texture)
        Uniform1i(Location(self.program,b'eyeAtlas'),3)
        ActiveTexture(0x84C0)
        Uniform1i(Location(self.program,b'brush'),0)
        for i,((vao,_,count),((vertices,faces),rgb,alpha)) in enumerate(zip(self.uploaded,self.layers)):
            Uniform1i(Location(self.program,b'skin'),int(i==0 and self.skin is not None and len(self.skin)==len(vertices)))
            Uniform1i(Location(self.program,b'detailed'),int(i==0 and self.skin_detail is not None and self.skin_fine))
            Uniform1i(Location(self.program,b'hasFreckles'),int(i==0 and self.skin_detail is not None))
            Uniform1i(Location(self.program,b'hasEyes'),int(i==0 and self.eye_atlas is not None and self.eye_coordinates is not None))
            Uniform1i(Location(self.program,b'hasScalp'),int(i==0 and self.scalp is not None and len(self.scalp.coordinates)==len(vertices)))
            Uniform1i(Location(self.program,b'groom'),int(self.finish is not None and faces is self.finish.faces))
            if alpha<1:
                Enable(0x0BE2)
                BlendFunc(0x0302,0x0303)
                DepthMask(0)
                if self.motion_data is None:
                    Disable(0x0B71)
                Enable(0x0B44)
                CullFace(0x0404)
            Uniform4f(Location(self.program,b'color'),*rgb,alpha)
            BindVertexArray(vao)
            DrawElements(0x0004,count,0x1405,None)
            DepthMask(1)
            Enable(0x0B71)
            Disable(0x0BE2)
            Disable(0x0B44)
        if self.brush is not None:
            if not self.brush_vao.value:
                GenVertexArrays(1,C.byref(self.brush_vao))
                GenBuffers(1,C.byref(self.brush_buffer))
            BindVertexArray(self.brush_vao)
            BindBuffer(0x8892,self.brush_buffer)
            BufferData(0x8892,self.brush.nbytes,self.brush.ctypes.data,0x88E0)
            EnableVertexAttribArray(0)
            VertexAttribPointer(0,3,0x1406,0,12,None)
            Uniform1i(Location(self.program,b'brush'),1)
            Disable(0x0B71)
            DrawArrays(0x0002,0,len(self.brush))
            Enable(0x0B71)
        BindVertexArray(0)
        UseProgram(0)

ViewportGL=function('Viewport',None,I,I,I,I)


def brush_hit(orbit, width, height, x, y, vertices, faces):
    """Return a metric ray hit and a barycentric surface location."""
    view, projection = orbit.matrices(width, height)
    right, up, back = view[:3,:3]
    target,eye = orbit.target_and_eye()
    direction = normalised(-back+right*((2*x/width-1)/projection[0,0])
                           +up*((1-2*y/height)/projection[1,1]))
    triangles=vertices[faces]
    a,b,c=triangles.transpose(1,0,2)
    first=b-a
    second=c-a
    cross=np.cross(direction,second)
    determinant=np.einsum('ij,ij->i',first,cross)
    valid=abs(determinant)>1e-10
    inv=np.divide(1.,determinant,out=np.zeros_like(determinant),where=valid)
    offset=eye-a
    u=np.einsum('ij,ij->i',offset,cross)*inv
    q=np.cross(offset,first)
    v=(q@direction)*inv
    distance=np.einsum('ij,ij->i',second,q)*inv
    valid&=(u>=0)&(v>=0)&(u+v<=1)&(distance>0)
    if valid.any():
        idx=int(np.argmin(np.where(valid,distance,np.inf)))
        normal=normalised(np.cross(first[idx],second[idx]))
        if normal@direction>0:
            normal=-normal
        return eye+direction*distance[idx],normal,idx,np.array((1-u[idx]-v[idx],u[idx],v[idx]))
    distance=((target-eye)@back)/(direction@back)
    return eye+direction*distance,back,None,None


def brush_ring(point,normal,diameter,hit):
    axis=np.eye(3)[np.argmin(abs(normal))]
    right=normalised(np.cross(axis,normal))
    up=np.cross(normal,right)
    phi=np.linspace(0,2*np.pi,96,endpoint=False)
    radius=diameter/2
    centre=point+normal*radius if hit else point
    return np.ascontiguousarray(centre+radius*(np.cos(phi)[:,None]*right+
                                             np.sin(phi)[:,None]*up),dtype='f4')
