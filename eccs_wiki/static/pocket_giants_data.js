window.ECCS_POCKET_GIANTS_V6 = {
  "version": "6.0.0",
  "webgl2_runtime_js": "\n(function(){\n  function hexToRgb(h){ return [((h>>16)&255)/255, ((h>>8)&255)/255, (h&255)/255]; }\n  function buildBox(sx, sy, sz){\n    const hx=sx*0.5, hy=sy*0.5, hz=sz*0.5;\n    const faces = [\n      {n:[0,0,1],  v:[[-hx,-hy,hz],[hx,-hy,hz],[hx,hy,hz],[-hx,hy,hz]]},\n      {n:[0,0,-1], v:[[hx,-hy,-hz],[-hx,-hy,-hz],[-hx,hy,-hz],[hx,hy,-hz]]},\n      {n:[0,1,0],  v:[[-hx,hy,hz],[hx,hy,hz],[hx,hy,-hz],[-hx,hy,-hz]]},\n      {n:[0,-1,0], v:[[-hx,-hy,-hz],[hx,-hy,-hz],[hx,-hy,hz],[-hx,-hy,hz]]},\n      {n:[1,0,0],  v:[[hx,-hy,hz],[hx,-hy,-hz],[hx,hy,-hz],[hx,hy,hz]]},\n      {n:[-1,0,0], v:[[-hx,-hy,-hz],[-hx,-hy,hz],[-hx,hy,hz],[-hx,hy,-hz]]},\n    ];\n    const pos=[], nrm=[];\n    for(const f of faces){\n      for(const tri of [[0,1,2],[0,2,3]]){\n        for(const i of tri){ pos.push(...f.v[i]); nrm.push(...f.n); }\n      }\n    }\n    return {pos:new Float32Array(pos), nrm:new Float32Array(nrm)};\n  }\n  function buildCyl(rad, h, segs){\n    const hy=h*0.5, pos=[], nrm=[], n=Math.max(8, segs|0);\n    for(let i=0;i<n;i++){\n      const a0=(i/n)*Math.PI*2, a1=((i+1)/n)*Math.PI*2;\n      const c0=Math.cos(a0), s0=Math.sin(a0), c1=Math.cos(a1), s1=Math.sin(a1);\n      const p00=[c0*rad,-hy,s0*rad], p10=[c1*rad,-hy,s1*rad], p11=[c1*rad,hy,s1*rad], p01=[c0*rad,hy,s0*rad];\n      for(const [p,nv] of [[p00,[c0,0,s0]],[p11,[c1,0,s1]],[p10,[c1,0,s1]],[p00,[c0,0,s0]],[p01,[c0,0,s0]],[p11,[c1,0,s1]]]){\n        pos.push(...p); nrm.push(...nv);\n      }\n      for(const p of [[0,hy,0],p11,p01]){ pos.push(...p); nrm.push(0,1,0); }\n      for(const p of [[0,-hy,0],p00,p10]){ pos.push(...p); nrm.push(0,-1,0); }\n    }\n    return {pos:new Float32Array(pos), nrm:new Float32Array(nrm)};\n  }\n  function buildTorus(R, r, segs){\n    const pos=[], nrm=[], nu=Math.max(12,segs|0), nv=14;\n    for(let i=0;i<nu;i++){\n      const u0=(i/nu)*Math.PI*2, u1=((i+1)/nu)*Math.PI*2;\n      for(let j=0;j<nv;j++){\n        const v0=(j/nv)*Math.PI*2, v1=((j+1)/nv)*Math.PI*2;\n        const pt=(u,v)=>{\n          const cu=Math.cos(u), su=Math.sin(u), cv=Math.cos(v), sv=Math.sin(v);\n          return {p:[(R+r*cv)*cu, r*sv, (R+r*cv)*su], n:[cv*cu, sv, cv*su]};\n        };\n        const q00=pt(u0,v0), q10=pt(u1,v0), q11=pt(u1,v1), q01=pt(u0,v1);\n        for(const q of [q00,q10,q11,q00,q11,q01]){ pos.push(...q.p); nrm.push(...q.n); }\n      }\n    }\n    return {pos:new Float32Array(pos), nrm:new Float32Array(nrm)};\n  }\n  function rotVec(v, rx, ry, rz){\n    let [x,y,z]=v;\n    if(rx){ const c=Math.cos(rx),s=Math.sin(rx); const ny=y*c-z*s, nz=y*s+z*c; y=ny; z=nz; }\n    if(ry){ const c=Math.cos(ry),s=Math.sin(ry); const nx=x*c+z*s, nz=-x*s+z*c; x=nx; z=nz; }\n    if(rz){ const c=Math.cos(rz),s=Math.sin(rz); const nx=x*c-y*s, ny=x*s+y*c; x=nx; y=ny; }\n    return [x,y,z];\n  }\n  function mat4Persp(fov, asp, near, far){\n    const f=1/Math.tan(fov*0.5), nf=1/(near-far);\n    return new Float32Array([f/asp,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);\n  }\n  function mat4LookAt(eye, target){\n    const zx=eye[0]-target[0], zy=eye[1]-target[1], zz=eye[2]-target[2];\n    const zl=Math.hypot(zx,zy,zz)||1; const z0=zx/zl, z1=zy/zl, z2=zz/zl;\n    let xx=z2, xy=0, xz=-z0; const xl=Math.hypot(xx,xy,xz)||1; xx/=xl; xz/=xl;\n    const y0=z1*xz-z2*xy, y1=z2*xx-z0*xz, y2=z0*xy-z1*xx;\n    return new Float32Array([\n      xx,y0,z0,0, xy,y1,z1,0, xz,y2,z2,0,\n      -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(y0*eye[0]+y1*eye[1]+y2*eye[2]), -(z0*eye[0]+z1*eye[1]+z2*eye[2]), 1\n    ]);\n  }\n  function mat4Mul(a,b){\n    const o=new Float32Array(16);\n    for(let c=0;c<4;c++) for(let r=0;r<4;r++)\n      o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];\n    return o;\n  }\n\n  window.mountZCadStudio = function(canvas, spec){\n    const gl = canvas.getContext('webgl2', {preserveDrawingBuffer:true, antialias:true})\n            || canvas.getContext('webgl', {preserveDrawingBuffer:true, antialias:true});\n    if(!gl){ throw new Error('WebGL context unavailable'); }\n    const vsSrc = `\n      attribute vec3 aPos; attribute vec3 aNrm;\n      uniform mat4 uVP; uniform vec3 uOffset; uniform vec3 uPivot; uniform vec3 uEuler;\n      varying vec3 vN; varying vec3 vW;\n      vec3 rot(vec3 v, vec3 e){\n        float cx=cos(e.x),sx=sin(e.x),cy=cos(e.y),sy=sin(e.y),cz=cos(e.z),sz=sin(e.z);\n        v = vec3(v.x, v.y*cx - v.z*sx, v.y*sx + v.z*cx);\n        v = vec3(v.x*cy + v.z*sy, v.y, -v.x*sy + v.z*cy);\n        v = vec3(v.x*cz - v.y*sz, v.x*sz + v.y*cz, v.z);\n        return v;\n      }\n      void main(){\n        vec3 p = rot(aPos - uPivot, uEuler) + uPivot + uOffset;\n        vW = p; vN = normalize(rot(aNrm, uEuler));\n        gl_Position = uVP * vec4(p, 1.0);\n      }`;\n    const fsSrc = `\n      precision highp float;\n      varying vec3 vN; varying vec3 vW;\n      uniform vec3 uAlbedo; uniform vec3 uEmissive; uniform float uMetal; uniform float uRough; uniform vec3 uEye;\n      void main(){\n        vec3 N = normalize(vN);\n        vec3 V = normalize(uEye - vW);\n        vec3 L1 = normalize(vec3(2.4, 3.6, 2.8));\n        vec3 L2 = normalize(vec3(-2.6, 1.4, -1.8));\n        vec3 L3 = normalize(vec3(0.0, -2.0, 2.2));\n        float d1 = max(dot(N,L1), 0.0);\n        float d2 = max(dot(N,L2), 0.0)*0.48;\n        float d3 = max(dot(N,L3), 0.0)*0.22;\n        vec3 H1 = normalize(L1 + V);\n        float shin = mix(128.0, 10.0, clamp(uRough, 0.05, 0.95));\n        float spec = pow(max(dot(N,H1), 0.0), shin) * mix(0.25, 1.35, uMetal);\n        float rim = pow(1.0 - max(dot(N,V), 0.0), 3.0) * 0.28;\n        vec3 base = uAlbedo * (0.18 + d1*0.92 + d2 + d3) + mix(vec3(1.0), uAlbedo, uMetal)*spec + vec3(0.55,0.68,0.9)*rim + uEmissive*0.65;\n        base = base / (base + vec3(0.85));\n        gl_FragColor = vec4(pow(base, vec3(1.0/2.15)), 1.0);\n      }`;\n    function compile(type, src){\n      const sh=gl.createShader(type); gl.shaderSource(sh, src); gl.compileShader(sh);\n      if(!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));\n      return sh;\n    }\n    const prog = gl.createProgram();\n    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));\n    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));\n    gl.linkProgram(prog);\n    if(!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));\n    gl.useProgram(prog);\n\n    const loc = {\n      aPos: gl.getAttribLocation(prog,'aPos'), aNrm: gl.getAttribLocation(prog,'aNrm'),\n      uVP: gl.getUniformLocation(prog,'uVP'), uOffset: gl.getUniformLocation(prog,'uOffset'),\n      uPivot: gl.getUniformLocation(prog,'uPivot'), uEuler: gl.getUniformLocation(prog,'uEuler'),\n      uAlbedo: gl.getUniformLocation(prog,'uAlbedo'), uEmissive: gl.getUniformLocation(prog,'uEmissive'),\n      uMetal: gl.getUniformLocation(prog,'uMetal'), uRough: gl.getUniformLocation(prog,'uRough'),\n      uEye: gl.getUniformLocation(prog,'uEye')\n    };\n\n    const meshes = [];\n    const bboxMin=[1e9,1e9,1e9], bboxMax=[-1e9,-1e9,-1e9];\n    const usedMats = new Set();\n    let totalTriangles = 0;\n\n    for(let pIdx=0; pIdx<(spec.parts||[]).length; pIdx++){\n      const rawP = spec.parts[pIdx];\n      const part = Array.isArray(rawP)\n        ? {name:'p'+pIdx, prim:rawP[0], size:rawP[1], pos:rawP[2], mat:rawP[3], group:rawP[4], pivot:rawP[5], rot:rawP[6]}\n        : rawP;\n      let g;\n      if(part.prim==='cyl') g = buildCyl(part.size[0], part.size[1], part.size[2]||20);\n      else if(part.prim==='torus') g = buildTorus(part.size[0], part.size[1], part.size[2]||24);\n      else g = buildBox(part.size[0], part.size[1], part.size[2]);\n\n      const rx=(part.rot&&part.rot[0])||0, ry=(part.rot&&part.rot[1])||0, rz=(part.rot&&part.rot[2])||0;\n      const px=part.pos[0], py=part.pos[1], pz=part.pos[2];\n      const worldPos = new Float32Array(g.pos.length);\n      const worldNrm = new Float32Array(g.nrm.length);\n      for(let i=0;i<g.pos.length;i+=3){\n        const rp = rotVec([g.pos[i], g.pos[i+1], g.pos[i+2]], rx, ry, rz);\n        const rn = rotVec([g.nrm[i], g.nrm[i+1], g.nrm[i+2]], rx, ry, rz);\n        worldPos[i]=rp[0]+px; worldPos[i+1]=rp[1]+py; worldPos[i+2]=rp[2]+pz;\n        worldNrm[i]=rn[0]; worldNrm[i+1]=rn[1]; worldNrm[i+2]=rn[2];\n        for(let k=0;k<3;k++){ bboxMin[k]=Math.min(bboxMin[k], worldPos[i+k]); bboxMax[k]=Math.max(bboxMax[k], worldPos[i+k]); }\n      }\n      const bPos=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,bPos); gl.bufferData(gl.ARRAY_BUFFER,worldPos,gl.STATIC_DRAW);\n      const bNrm=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,bNrm); gl.bufferData(gl.ARRAY_BUFFER,worldNrm,gl.STATIC_DRAW);\n      const mKey = part.mat || 'primary';\n      usedMats.add(mKey);\n      totalTriangles += (worldPos.length / 9);\n      meshes.push({\n        name: part.name, group: part.group||'base', mat: spec.materials[mKey] || spec.materials.primary,\n        centroid: [px,py,pz], pivot: part.pivot || [px,py,pz],\n        bPos, bNrm, count: worldPos.length/3, rawPos: worldPos, rawNrm: worldNrm\n      });\n    }\n\n    const state = {yaw: 0.62, pitch: 0.44, dist: 4.15, articulation: 0.35, explode: 0.0, wireframe: false};\n    function computeGroupEuler(grp, art){\n      const rad = (art * (spec.joint_deg || 95) * Math.PI) / 180.0;\n      if(grp==='lid') return [-rad*0.72, 0, 0];\n      if(grp==='rotor_cw') return [0, art*Math.PI*2.0, 0];\n      if(grp==='rotor_ccw') return [0, -art*Math.PI*2.0, 0];\n      if(grp==='yaw' || grp==='jog') return [0, rad*0.9, 0];\n      return [0,0,0];\n    }\n\n    function render(){\n      const w=canvas.width, h=canvas.height;\n      gl.viewport(0,0,w,h);\n      gl.enable(gl.DEPTH_TEST);\n      gl.clearColor(0.045, 0.055, 0.075, 1.0);\n      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);\n      const eye = [\n        Math.cos(state.pitch)*Math.sin(state.yaw)*state.dist,\n        Math.sin(state.pitch)*state.dist,\n        Math.cos(state.pitch)*Math.cos(state.yaw)*state.dist\n      ];\n      const vp = mat4Mul(mat4Persp(0.68, w/Math.max(h,1), 0.1, 40.0), mat4LookAt(eye, [0,0,0]));\n      gl.uniformMatrix4fv(loc.uVP, false, vp);\n      gl.uniform3fv(loc.uEye, eye);\n\n      for(const m of meshes){\n        const eul = computeGroupEuler(m.group, state.articulation);\n        const off = [m.centroid[0]*state.explode, m.centroid[1]*state.explode, m.centroid[2]*state.explode];\n        gl.uniform3fv(loc.uOffset, off);\n        gl.uniform3fv(loc.uPivot, m.pivot);\n        gl.uniform3fv(loc.uEuler, eul);\n        gl.uniform3fv(loc.uAlbedo, hexToRgb(m.mat.hex));\n        gl.uniform3fv(loc.uEmissive, hexToRgb(m.mat.e||0));\n        gl.uniform1f(loc.uMetal, m.mat.m);\n        gl.uniform1f(loc.uRough, m.mat.r);\n\n        gl.bindBuffer(gl.ARRAY_BUFFER, m.bPos);\n        gl.enableVertexAttribArray(loc.aPos);\n        gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);\n        gl.bindBuffer(gl.ARRAY_BUFFER, m.bNrm);\n        gl.enableVertexAttribArray(loc.aNrm);\n        gl.vertexAttribPointer(loc.aNrm, 3, gl.FLOAT, false, 0, 0);\n        gl.drawArrays(state.wireframe ? gl.LINES : gl.TRIANGLES, 0, m.count);\n      }\n    }\n\n    function exportASCIISTL(){\n      const lines = [`solid ${spec.id || 'zcad_pocket_giant'}`];\n      for(const m of meshes){\n        const eul = computeGroupEuler(m.group, state.articulation);\n        for(let i=0;i<m.rawPos.length;i+=9){\n          const n = rotVec([m.rawNrm[i],m.rawNrm[i+1],m.rawNrm[i+2]], eul[0],eul[1],eul[2]);\n          lines.push(`  facet normal ${n[0].toFixed(5)} ${n[1].toFixed(5)} ${n[2].toFixed(5)}`);\n          lines.push('    outer loop');\n          for(let v=0;v<9;v+=3){\n            const rel = [m.rawPos[i+v]-m.pivot[0], m.rawPos[i+v+1]-m.pivot[1], m.rawPos[i+v+2]-m.pivot[2]];\n            const rv = rotVec(rel, eul[0],eul[1],eul[2]);\n            const wx = (rv[0]+m.pivot[0])*25.0, wy = (rv[1]+m.pivot[1])*25.0, wz = (rv[2]+m.pivot[2])*25.0;\n            lines.push(`      vertex ${wx.toFixed(4)} ${wy.toFixed(4)} ${wz.toFixed(4)}`);\n          }\n          lines.push('    endloop');\n          lines.push('  endfacet');\n        }\n      }\n      lines.push(`endsolid ${spec.id || 'zcad_pocket_giant'}`);\n      return lines.join('\\n');\n    }\n\n    render();\n    const vol = Math.max(0,bboxMax[0]-bboxMin[0])*Math.max(0,bboxMax[1]-bboxMin[1])*Math.max(0,bboxMax[2]-bboxMin[2]);\n    window.__ZCAD_TELEMETRY__ = {\n      ok: true,\n      mesh_count: meshes.length,\n      triangle_count: totalTriangles,\n      distinct_materials: usedMats.size,\n      light_count: 3,\n      bbox_extents: [+(bboxMax[0]-bboxMin[0]).toFixed(4), +(bboxMax[1]-bboxMin[1]).toFixed(4), +(bboxMax[2]-bboxMin[2]).toFixed(4)],\n      bbox_volume: +vol.toFixed(5)\n    };\n    return {state, render, exportASCIISTL, telemetry: window.__ZCAD_TELEMETRY__};\n  };\n})();\n",
  "exp56_summary": {
    "hardware": {
      "gpu_name": "Tesla T4",
      "torch_version": "2.14.1+cu130"
    },
    "sample_sizes": {
      "n_contrast_prompts": 144,
      "n_contrast_pairs": 72,
      "n_train_axes": 8,
      "n_held_out_unseen_axes": 4,
      "n_x_world_trivia_probes": 80,
      "n_zy_procedural_probes": 80,
      "n_held_out_agentic_bpb_traces": 240,
      "n_disjoint_train_bpb_traces": 160
    },
    "models": {
      "r1_qwen_7b_donor": {
        "repo": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "params_m": 7615.0,
        "architecture_family": "dense_transformer",
        "hidden_size": 3584,
        "num_layers": 28,
        "ffn_down_module": "mlp.down_proj",
        "operator_layer_counts": {
          "full_attention": 28
        },
        "executive_orthogonality_x_vs_zy": {
          "max_cos_principal": 0.9667420003046803,
          "mean_cos_principal": 0.30680710680367557,
          "min_sin2_orthogonality": 0.06540990484690556,
          "mean_sin2_orthogonality": 0.7596872780062984
        },
        "scaling_law_probes_160": {
          "x_world_trivia_acc_80_stock": 0.7625,
          "zy_procedural_verify_acc_80_stock": 0.1875,
          "zy_procedural_verify_acc_80_post_eccs": 0.1875,
          "x_world_trivia_acc_80_post_eccs": 0.7625,
          "x_world_trivia_acc_80_vanilla_lora": null
        },
        "agentic_bpb_held_out_240": {
          "stock_1loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.23372,
            "mean_trace_bpb": 0.28521,
            "median_trace_bpb": 0.27606,
            "ci95_low": 0.21207,
            "ci95_high": 0.25453
          }
        },
        "elapsed_s": 940.5
      },
      "smollm2_135m": {
        "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "architecture_family": "dense_transformer",
        "hidden_size": 576,
        "num_layers": 30,
        "ffn_down_module": "mlp.down_proj",
        "operator_layer_counts": {
          "full_attention": 30
        },
        "executive_orthogonality_x_vs_zy": {
          "max_cos_principal": 0.36116500935675006,
          "mean_cos_principal": 0.23421052097234335,
          "min_sin2_orthogonality": 0.8695598360163387,
          "mean_sin2_orthogonality": 0.9334162189877299
        },
        "scaling_law_probes_160": {
          "x_world_trivia_acc_80_stock": 0.5875,
          "zy_procedural_verify_acc_80_stock": 0.3375,
          "zy_procedural_verify_acc_80_post_eccs": 0.825,
          "x_world_trivia_acc_80_post_eccs": 0.6125,
          "x_world_trivia_acc_80_vanilla_lora": 0.6125
        },
        "agentic_bpb_held_out_240": {
          "stock_1loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.32733,
            "mean_trace_bpb": 0.42638,
            "median_trace_bpb": 0.38299,
            "ci95_low": 0.28918,
            "ci95_high": 0.36376
          },
          "shared_microloop_2pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.32764,
            "mean_trace_bpb": 0.42669,
            "median_trace_bpb": 0.38358,
            "ci95_low": 0.28945,
            "ci95_high": 0.36397
          },
          "shared_microloop_3pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.3282,
            "mean_trace_bpb": 0.42729,
            "median_trace_bpb": 0.38469,
            "ci95_low": 0.28998,
            "ci95_high": 0.36444
          },
          "shared_microloop_4pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.32898,
            "mean_trace_bpb": 0.42813,
            "median_trace_bpb": 0.38583,
            "ci95_low": 0.29068,
            "ci95_high": 0.36517
          },
          "zero_grad_downward_r1_7b_compile": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 2.57812,
            "mean_trace_bpb": 2.79485,
            "median_trace_bpb": 2.95844,
            "ci95_low": 2.48621,
            "ci95_high": 2.67574
          },
          "matched_random_subspace_control": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.88647,
            "mean_trace_bpb": 1.02782,
            "median_trace_bpb": 1.02446,
            "ci95_low": 0.82322,
            "ci95_high": 0.94709
          },
          "eccs_subspace_lora_1pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.07276,
            "mean_trace_bpb": 0.08651,
            "median_trace_bpb": 0.01079,
            "ci95_low": 0.05918,
            "ci95_high": 0.0882
          },
          "eccs_subspace_lora_plus_3loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.07358,
            "mean_trace_bpb": 0.08749,
            "median_trace_bpb": 0.01112,
            "ci95_low": 0.05983,
            "ci95_high": 0.0892
          },
          "vanilla_random_init_lora": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.07002,
            "mean_trace_bpb": 0.0831,
            "median_trace_bpb": 0.01036,
            "ci95_low": 0.05691,
            "ci95_high": 0.08467
          }
        },
        "elapsed_s": 237.79
      },
      "lfm25_350m": {
        "repo": "LiquidAI/LFM2.5-350M",
        "params_m": 350.0,
        "architecture_family": "liquid_lfm2_hybrid",
        "hidden_size": 1024,
        "num_layers": 16,
        "ffn_down_module": "feed_forward.w2",
        "operator_layer_counts": {
          "short_conv": 10,
          "full_attention": 6
        },
        "executive_orthogonality_x_vs_zy": {
          "max_cos_principal": 0.32434606454461573,
          "mean_cos_principal": 0.21787959614587632,
          "min_sin2_orthogonality": 0.89479963041442,
          "mean_sin2_orthogonality": 0.9481750911111179
        },
        "scaling_law_probes_160": {
          "x_world_trivia_acc_80_stock": 0.475,
          "zy_procedural_verify_acc_80_stock": 0.3,
          "zy_procedural_verify_acc_80_post_eccs": 0.6,
          "x_world_trivia_acc_80_post_eccs": 0.6375,
          "x_world_trivia_acc_80_vanilla_lora": 0.6
        },
        "agentic_bpb_held_out_240": {
          "stock_1loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.45386,
            "mean_trace_bpb": 0.58209,
            "median_trace_bpb": 0.50662,
            "ci95_low": 0.40266,
            "ci95_high": 0.50269
          },
          "shared_microloop_2pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.45543,
            "mean_trace_bpb": 0.58344,
            "median_trace_bpb": 0.50571,
            "ci95_low": 0.40403,
            "ci95_high": 0.50457
          },
          "shared_microloop_3pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.4586,
            "mean_trace_bpb": 0.58661,
            "median_trace_bpb": 0.5064,
            "ci95_low": 0.4069,
            "ci95_high": 0.50777
          },
          "shared_microloop_4pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.46342,
            "mean_trace_bpb": 0.59167,
            "median_trace_bpb": 0.50945,
            "ci95_low": 0.41159,
            "ci95_high": 0.51273
          },
          "zero_grad_downward_r1_7b_compile": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 1.15874,
            "mean_trace_bpb": 1.38168,
            "median_trace_bpb": 1.21544,
            "ci95_low": 1.06936,
            "ci95_high": 1.24583
          },
          "matched_random_subspace_control": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.47748,
            "mean_trace_bpb": 0.60877,
            "median_trace_bpb": 0.52809,
            "ci95_low": 0.42585,
            "ci95_high": 0.52579
          },
          "eccs_subspace_lora_1pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.03898,
            "mean_trace_bpb": 0.04265,
            "median_trace_bpb": 0.01609,
            "ci95_low": 0.03289,
            "ci95_high": 0.0456
          },
          "eccs_subspace_lora_plus_3loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.03963,
            "mean_trace_bpb": 0.04335,
            "median_trace_bpb": 0.01758,
            "ci95_low": 0.0334,
            "ci95_high": 0.04626
          },
          "vanilla_random_init_lora": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.02998,
            "mean_trace_bpb": 0.03448,
            "median_trace_bpb": 0.00465,
            "ci95_low": 0.02465,
            "ci95_high": 0.03606
          }
        },
        "elapsed_s": 306.35
      },
      "smollm2_360m": {
        "repo": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "params_m": 360.0,
        "architecture_family": "dense_transformer",
        "hidden_size": 960,
        "num_layers": 32,
        "ffn_down_module": "mlp.down_proj",
        "operator_layer_counts": {
          "full_attention": 32
        },
        "executive_orthogonality_x_vs_zy": {
          "max_cos_principal": 0.34911225264522167,
          "mean_cos_principal": 0.18065830088480264,
          "min_sin2_orthogonality": 0.8781206350529789,
          "mean_sin2_orthogonality": 0.9555962765291682
        },
        "scaling_law_probes_160": {
          "x_world_trivia_acc_80_stock": 0.7375,
          "zy_procedural_verify_acc_80_stock": 0.25,
          "zy_procedural_verify_acc_80_post_eccs": 0.4,
          "x_world_trivia_acc_80_post_eccs": 0.1375,
          "x_world_trivia_acc_80_vanilla_lora": null
        },
        "agentic_bpb_held_out_240": {
          "stock_1loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.24571,
            "mean_trace_bpb": 0.32033,
            "median_trace_bpb": 0.31528,
            "ci95_low": 0.21595,
            "ci95_high": 0.27335
          },
          "shared_microloop_2pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.24546,
            "mean_trace_bpb": 0.31997,
            "median_trace_bpb": 0.3146,
            "ci95_low": 0.21575,
            "ci95_high": 0.27305
          },
          "shared_microloop_3pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.24537,
            "mean_trace_bpb": 0.3198,
            "median_trace_bpb": 0.31406,
            "ci95_low": 0.21568,
            "ci95_high": 0.27292
          },
          "shared_microloop_4pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.24542,
            "mean_trace_bpb": 0.31982,
            "median_trace_bpb": 0.31357,
            "ci95_low": 0.21576,
            "ci95_high": 0.27299
          },
          "zero_grad_downward_r1_7b_compile": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 2.63017,
            "mean_trace_bpb": 2.8343,
            "median_trace_bpb": 2.70722,
            "ci95_low": 2.55006,
            "ci95_high": 2.71316
          },
          "matched_random_subspace_control": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.50703,
            "mean_trace_bpb": 0.62681,
            "median_trace_bpb": 0.59343,
            "ci95_low": 0.46064,
            "ci95_high": 0.55304
          }
        },
        "elapsed_s": 143.22
      },
      "qwen25_0_5b": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "architecture_family": "dense_transformer",
        "hidden_size": 896,
        "num_layers": 24,
        "ffn_down_module": "mlp.down_proj",
        "operator_layer_counts": {
          "full_attention": 24
        },
        "executive_orthogonality_x_vs_zy": {
          "max_cos_principal": 0.40727505635089867,
          "mean_cos_principal": 0.233106261818161,
          "min_sin2_orthogonality": 0.8341270284743723,
          "mean_sin2_orthogonality": 0.9263696408789399
        },
        "scaling_law_probes_160": {
          "x_world_trivia_acc_80_stock": 0.825,
          "zy_procedural_verify_acc_80_stock": 0.2,
          "zy_procedural_verify_acc_80_post_eccs": 0.5875,
          "x_world_trivia_acc_80_post_eccs": 0.85,
          "x_world_trivia_acc_80_vanilla_lora": 0.8625
        },
        "agentic_bpb_held_out_240": {
          "stock_1loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.2087,
            "mean_trace_bpb": 0.26711,
            "median_trace_bpb": 0.27886,
            "ci95_low": 0.18413,
            "ci95_high": 0.23179
          },
          "shared_microloop_2pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.20906,
            "mean_trace_bpb": 0.26762,
            "median_trace_bpb": 0.27911,
            "ci95_low": 0.1844,
            "ci95_high": 0.23225
          },
          "shared_microloop_3pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.20963,
            "mean_trace_bpb": 0.26839,
            "median_trace_bpb": 0.2797,
            "ci95_low": 0.18485,
            "ci95_high": 0.23299
          },
          "shared_microloop_4pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.21039,
            "mean_trace_bpb": 0.26942,
            "median_trace_bpb": 0.28037,
            "ci95_low": 0.18551,
            "ci95_high": 0.23392
          },
          "zero_grad_downward_r1_7b_compile": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.68635,
            "mean_trace_bpb": 0.78876,
            "median_trace_bpb": 0.77504,
            "ci95_low": 0.63661,
            "ci95_high": 0.73566
          },
          "matched_random_subspace_control": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.23113,
            "mean_trace_bpb": 0.29204,
            "median_trace_bpb": 0.29543,
            "ci95_low": 0.20386,
            "ci95_high": 0.25723
          },
          "eccs_subspace_lora_1pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.02615,
            "mean_trace_bpb": 0.03041,
            "median_trace_bpb": 0.00496,
            "ci95_low": 0.02082,
            "ci95_high": 0.03134
          },
          "eccs_subspace_lora_plus_3loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.02617,
            "mean_trace_bpb": 0.03037,
            "median_trace_bpb": 0.00592,
            "ci95_low": 0.02089,
            "ci95_high": 0.03132
          },
          "vanilla_random_init_lora": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.02649,
            "mean_trace_bpb": 0.03059,
            "median_trace_bpb": 0.00191,
            "ci95_low": 0.02103,
            "ci95_high": 0.03227
          }
        },
        "elapsed_s": 257.66
      },
      "lfm25_1_2b": {
        "repo": "LiquidAI/LFM2.5-1.2B-Instruct",
        "params_m": 1170.0,
        "architecture_family": "liquid_lfm2_hybrid",
        "hidden_size": 2048,
        "num_layers": 16,
        "ffn_down_module": "feed_forward.w2",
        "operator_layer_counts": {
          "short_conv": 10,
          "full_attention": 6
        },
        "executive_orthogonality_x_vs_zy": {
          "max_cos_principal": 0.20666741723828772,
          "mean_cos_principal": 0.11845788220194431,
          "min_sin2_orthogonality": 0.9572885786520555,
          "mean_sin2_orthogonality": 0.9807154320974718
        },
        "scaling_law_probes_160": {
          "x_world_trivia_acc_80_stock": 0.9125,
          "zy_procedural_verify_acc_80_stock": 0.2,
          "zy_procedural_verify_acc_80_post_eccs": 0.3,
          "x_world_trivia_acc_80_post_eccs": 0.625,
          "x_world_trivia_acc_80_vanilla_lora": null
        },
        "agentic_bpb_held_out_240": {
          "stock_1loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.24396,
            "mean_trace_bpb": 0.31656,
            "median_trace_bpb": 0.31657,
            "ci95_low": 0.21535,
            "ci95_high": 0.27163
          },
          "shared_microloop_2pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.24706,
            "mean_trace_bpb": 0.32051,
            "median_trace_bpb": 0.31921,
            "ci95_low": 0.2181,
            "ci95_high": 0.27512
          },
          "shared_microloop_3pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.25054,
            "mean_trace_bpb": 0.32502,
            "median_trace_bpb": 0.32222,
            "ci95_low": 0.22112,
            "ci95_high": 0.27905
          },
          "shared_microloop_4pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.25441,
            "mean_trace_bpb": 0.33008,
            "median_trace_bpb": 0.32556,
            "ci95_low": 0.22445,
            "ci95_high": 0.28341
          },
          "zero_grad_downward_r1_7b_compile": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.32069,
            "mean_trace_bpb": 0.40614,
            "median_trace_bpb": 0.38036,
            "ci95_low": 0.28639,
            "ci95_high": 0.35527
          },
          "matched_random_subspace_control": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.23698,
            "mean_trace_bpb": 0.30635,
            "median_trace_bpb": 0.31537,
            "ci95_low": 0.20955,
            "ci95_high": 0.26374
          }
        },
        "elapsed_s": 248.56
      },
      "ouro_1_4b": {
        "repo": "ByteDance/Ouro-1.4B",
        "status": "load_error",
        "error": "'default'"
      },
      "lfm3_1_7b": {
        "repo": "LiquidAI/LFM3-1.7B",
        "params_m": 1720.0,
        "architecture_family": "liquid_lfm3_hybrid",
        "hidden_size": 2048,
        "num_layers": 24,
        "ffn_down_module": "feed_forward.w2",
        "operator_layer_counts": {
          "short_conv": 13,
          "sliding_attention": 5,
          "full_attention": 6
        },
        "executive_orthogonality_x_vs_zy": {
          "max_cos_principal": 0.48837918903205846,
          "mean_cos_principal": 0.24182662658756238,
          "min_sin2_orthogonality": 0.7614857677203889,
          "mean_sin2_orthogonality": 0.919644605495233
        },
        "scaling_law_probes_160": {
          "x_world_trivia_acc_80_stock": 0.9,
          "zy_procedural_verify_acc_80_stock": 0.3,
          "zy_procedural_verify_acc_80_post_eccs": 1.0,
          "x_world_trivia_acc_80_post_eccs": 0.9375,
          "x_world_trivia_acc_80_vanilla_lora": 0.95
        },
        "agentic_bpb_held_out_240": {
          "stock_1loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.30723,
            "mean_trace_bpb": 0.38597,
            "median_trace_bpb": 0.39068,
            "ci95_low": 0.27354,
            "ci95_high": 0.33919
          },
          "shared_microloop_2pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.3063,
            "mean_trace_bpb": 0.38501,
            "median_trace_bpb": 0.39102,
            "ci95_low": 0.27256,
            "ci95_high": 0.33822
          },
          "shared_microloop_3pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.30558,
            "mean_trace_bpb": 0.38428,
            "median_trace_bpb": 0.39154,
            "ci95_low": 0.2718,
            "ci95_high": 0.33748
          },
          "shared_microloop_4pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.30501,
            "mean_trace_bpb": 0.38372,
            "median_trace_bpb": 0.39259,
            "ci95_low": 0.27133,
            "ci95_high": 0.33691
          },
          "zero_grad_downward_r1_7b_compile": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.4684,
            "mean_trace_bpb": 0.58357,
            "median_trace_bpb": 0.56013,
            "ci95_low": 0.4231,
            "ci95_high": 0.51303
          },
          "matched_random_subspace_control": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.34016,
            "mean_trace_bpb": 0.43001,
            "median_trace_bpb": 0.44221,
            "ci95_low": 0.30274,
            "ci95_high": 0.37599
          },
          "eccs_subspace_lora_1pass": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.01063,
            "mean_trace_bpb": 0.0126,
            "median_trace_bpb": 0.00055,
            "ci95_low": 0.00759,
            "ci95_high": 0.0143
          },
          "eccs_subspace_lora_plus_3loop": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.01075,
            "mean_trace_bpb": 0.01275,
            "median_trace_bpb": 0.00064,
            "ci95_low": 0.00767,
            "ci95_high": 0.01444
          },
          "vanilla_random_init_lora": {
            "n_traces": 240,
            "total_target_utf8_bytes": 76932,
            "corpus_agentic_bpb": 0.01248,
            "mean_trace_bpb": 0.01463,
            "median_trace_bpb": 0.00058,
            "ci95_low": 0.00899,
            "ci95_high": 0.01672
          }
        },
        "elapsed_s": 640.14
      }
    },
    "zero_param_rsa_zy": {
      "smollm2_135m": {
        "smollm2_135m": {
          "pearson_r": 1.0,
          "mantel_p_value": 0.0,
          "fitted_parameters": 0
        },
        "lfm25_350m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.597343,
          "spearman_rho": 0.552775,
          "null_mean": 0.001578,
          "null_std": 0.030267,
          "z_score": 19.6835,
          "mantel_p_value": 0.000333
        },
        "smollm2_360m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.734855,
          "spearman_rho": 0.701589,
          "null_mean": 0.000298,
          "null_std": 0.029299,
          "z_score": 25.0708,
          "mantel_p_value": 0.000333
        },
        "qwen25_0_5b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.62297,
          "spearman_rho": 0.582436,
          "null_mean": 0.000876,
          "null_std": 0.02909,
          "z_score": 21.3849,
          "mantel_p_value": 0.000333
        },
        "lfm25_1_2b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.530487,
          "spearman_rho": 0.482187,
          "null_mean": 0.000205,
          "null_std": 0.029324,
          "z_score": 18.0833,
          "mantel_p_value": 0.000333
        },
        "lfm3_1_7b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.384594,
          "spearman_rho": 0.340924,
          "null_mean": 7.6e-05,
          "null_std": 0.029473,
          "z_score": 13.0465,
          "mantel_p_value": 0.000333
        },
        "r1_qwen_7b_donor": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.094252,
          "spearman_rho": 0.148789,
          "null_mean": 0.000137,
          "null_std": 0.030465,
          "z_score": 3.0893,
          "mantel_p_value": 0.012662
        }
      },
      "lfm25_350m": {
        "smollm2_135m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.597343,
          "spearman_rho": 0.552775,
          "null_mean": 0.000679,
          "null_std": 0.030104,
          "z_score": 19.8203,
          "mantel_p_value": 0.000333
        },
        "lfm25_350m": {
          "pearson_r": 1.0,
          "mantel_p_value": 0.0,
          "fitted_parameters": 0
        },
        "smollm2_360m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.630802,
          "spearman_rho": 0.59255,
          "null_mean": 0.000482,
          "null_std": 0.02959,
          "z_score": 21.3021,
          "mantel_p_value": 0.000333
        },
        "qwen25_0_5b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.62322,
          "spearman_rho": 0.572959,
          "null_mean": 0.000726,
          "null_std": 0.029473,
          "z_score": 21.121,
          "mantel_p_value": 0.000333
        },
        "lfm25_1_2b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.625634,
          "spearman_rho": 0.553798,
          "null_mean": 0.000769,
          "null_std": 0.029945,
          "z_score": 20.8669,
          "mantel_p_value": 0.000333
        },
        "lfm3_1_7b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.433717,
          "spearman_rho": 0.375086,
          "null_mean": 0.00034,
          "null_std": 0.029871,
          "z_score": 14.5081,
          "mantel_p_value": 0.000333
        },
        "r1_qwen_7b_donor": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.087952,
          "spearman_rho": 0.096167,
          "null_mean": 0.000201,
          "null_std": 0.027712,
          "z_score": 3.1665,
          "mantel_p_value": 0.013995
        }
      },
      "smollm2_360m": {
        "smollm2_135m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.734855,
          "spearman_rho": 0.701589,
          "null_mean": 0.001278,
          "null_std": 0.030052,
          "z_score": 24.4106,
          "mantel_p_value": 0.000333
        },
        "lfm25_350m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.630802,
          "spearman_rho": 0.59255,
          "null_mean": 0.00102,
          "null_std": 0.030378,
          "z_score": 20.7316,
          "mantel_p_value": 0.000333
        },
        "smollm2_360m": {
          "pearson_r": 1.0,
          "mantel_p_value": 0.0,
          "fitted_parameters": 0
        },
        "qwen25_0_5b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.667823,
          "spearman_rho": 0.623419,
          "null_mean": 0.001201,
          "null_std": 0.029979,
          "z_score": 22.236,
          "mantel_p_value": 0.000333
        },
        "lfm25_1_2b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.558255,
          "spearman_rho": 0.495188,
          "null_mean": 0.000365,
          "null_std": 0.030023,
          "z_score": 18.5818,
          "mantel_p_value": 0.000333
        },
        "lfm3_1_7b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.394043,
          "spearman_rho": 0.340103,
          "null_mean": 8.3e-05,
          "null_std": 0.029943,
          "z_score": 13.1572,
          "mantel_p_value": 0.000333
        },
        "r1_qwen_7b_donor": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.092449,
          "spearman_rho": 0.127945,
          "null_mean": -8e-05,
          "null_std": 0.027952,
          "z_score": 3.3103,
          "mantel_p_value": 0.010996
        }
      },
      "qwen25_0_5b": {
        "smollm2_135m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.62297,
          "spearman_rho": 0.582436,
          "null_mean": 0.001051,
          "null_std": 0.030027,
          "z_score": 20.712,
          "mantel_p_value": 0.000333
        },
        "lfm25_350m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.62322,
          "spearman_rho": 0.572959,
          "null_mean": 0.001578,
          "null_std": 0.03047,
          "z_score": 20.4015,
          "mantel_p_value": 0.000333
        },
        "smollm2_360m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.667823,
          "spearman_rho": 0.623419,
          "null_mean": 0.00051,
          "null_std": 0.030055,
          "z_score": 22.2032,
          "mantel_p_value": 0.000333
        },
        "qwen25_0_5b": {
          "pearson_r": 1.0,
          "mantel_p_value": 0.0,
          "fitted_parameters": 0
        },
        "lfm25_1_2b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.590906,
          "spearman_rho": 0.524507,
          "null_mean": 0.000405,
          "null_std": 0.029895,
          "z_score": 19.7522,
          "mantel_p_value": 0.000333
        },
        "lfm3_1_7b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.479211,
          "spearman_rho": 0.415126,
          "null_mean": 0.000286,
          "null_std": 0.030294,
          "z_score": 15.809,
          "mantel_p_value": 0.000333
        },
        "r1_qwen_7b_donor": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.116972,
          "spearman_rho": 0.147219,
          "null_mean": 0.000432,
          "null_std": 0.028439,
          "z_score": 4.0978,
          "mantel_p_value": 0.004665
        }
      },
      "lfm25_1_2b": {
        "smollm2_135m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.530487,
          "spearman_rho": 0.482187,
          "null_mean": 0.001098,
          "null_std": 0.030289,
          "z_score": 17.4781,
          "mantel_p_value": 0.000333
        },
        "lfm25_350m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.625634,
          "spearman_rho": 0.553798,
          "null_mean": 0.001516,
          "null_std": 0.030324,
          "z_score": 20.5819,
          "mantel_p_value": 0.000333
        },
        "smollm2_360m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.558255,
          "spearman_rho": 0.495188,
          "null_mean": 0.000312,
          "null_std": 0.030127,
          "z_score": 18.5197,
          "mantel_p_value": 0.000333
        },
        "qwen25_0_5b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.590906,
          "spearman_rho": 0.524507,
          "null_mean": 0.00081,
          "null_std": 0.029632,
          "z_score": 19.9141,
          "mantel_p_value": 0.000333
        },
        "lfm25_1_2b": {
          "pearson_r": 1.0,
          "mantel_p_value": 0.0,
          "fitted_parameters": 0
        },
        "lfm3_1_7b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.370611,
          "spearman_rho": 0.293806,
          "null_mean": 0.000248,
          "null_std": 0.031094,
          "z_score": 11.911,
          "mantel_p_value": 0.000333
        },
        "r1_qwen_7b_donor": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.14382,
          "spearman_rho": 0.13683,
          "null_mean": 0.000494,
          "null_std": 0.026427,
          "z_score": 5.4234,
          "mantel_p_value": 0.001
        }
      },
      "lfm3_1_7b": {
        "smollm2_135m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.384594,
          "spearman_rho": 0.340924,
          "null_mean": 0.000674,
          "null_std": 0.030122,
          "z_score": 12.7453,
          "mantel_p_value": 0.000333
        },
        "lfm25_350m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.433717,
          "spearman_rho": 0.375086,
          "null_mean": 0.00085,
          "null_std": 0.030587,
          "z_score": 14.1519,
          "mantel_p_value": 0.000333
        },
        "smollm2_360m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.394043,
          "spearman_rho": 0.340103,
          "null_mean": 0.000503,
          "null_std": 0.030621,
          "z_score": 12.8518,
          "mantel_p_value": 0.000333
        },
        "qwen25_0_5b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.479211,
          "spearman_rho": 0.415126,
          "null_mean": 0.001311,
          "null_std": 0.030537,
          "z_score": 15.65,
          "mantel_p_value": 0.000333
        },
        "lfm25_1_2b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.370611,
          "spearman_rho": 0.293806,
          "null_mean": 0.000269,
          "null_std": 0.030227,
          "z_score": 12.252,
          "mantel_p_value": 0.000333
        },
        "lfm3_1_7b": {
          "pearson_r": 1.0,
          "mantel_p_value": 0.0,
          "fitted_parameters": 0
        },
        "r1_qwen_7b_donor": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.073041,
          "spearman_rho": 0.079968,
          "null_mean": -0.000177,
          "null_std": 0.026537,
          "z_score": 2.7591,
          "mantel_p_value": 0.021326
        }
      },
      "r1_qwen_7b_donor": {
        "smollm2_135m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.094252,
          "spearman_rho": 0.148789,
          "null_mean": 0.000421,
          "null_std": 0.031369,
          "z_score": 2.9912,
          "mantel_p_value": 0.016328
        },
        "lfm25_350m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.087952,
          "spearman_rho": 0.096167,
          "null_mean": 0.000303,
          "null_std": 0.027494,
          "z_score": 3.1879,
          "mantel_p_value": 0.01133
        },
        "smollm2_360m": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.092449,
          "spearman_rho": 0.127945,
          "null_mean": 0.00065,
          "null_std": 0.02815,
          "z_score": 3.2611,
          "mantel_p_value": 0.009663
        },
        "qwen25_0_5b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.116972,
          "spearman_rho": 0.147219,
          "null_mean": 0.000771,
          "null_std": 0.028486,
          "z_score": 4.0792,
          "mantel_p_value": 0.003999
        },
        "lfm25_1_2b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.14382,
          "spearman_rho": 0.13683,
          "null_mean": 0.0002,
          "null_std": 0.026028,
          "z_score": 5.5178,
          "mantel_p_value": 0.000333
        },
        "lfm3_1_7b": {
          "n_items": 48,
          "n_pairs": 1128,
          "fitted_parameters": 0,
          "pearson_r": 0.073041,
          "spearman_rho": 0.079968,
          "null_mean": 0.000113,
          "null_std": 0.026624,
          "z_score": 2.7392,
          "mantel_p_value": 0.020993
        },
        "r1_qwen_7b_donor": {
          "pearson_r": 1.0,
          "mantel_p_value": 0.0,
          "fitted_parameters": 0
        }
      }
    },
    "held_out_transfer": {
      "smollm2_135m": {
        "all_axes_48train_24heldout": {
          "n_train": 54,
          "n_held_out": 18,
          "train_fit_cosine_mean": 0.65963,
          "held_out_cosine_mean": 0.10214,
          "held_out_cosine_per_item": [
            -0.04103,
            -0.10064,
            0.14012,
            0.34867,
            -0.00947,
            0.19242,
            0.05285,
            0.27053,
            0.21846,
            -0.10717,
            0.30334,
            0.1366,
            -0.13864,
            0.13952,
            0.12622,
            0.12515,
            0.05811,
            0.12338
          ],
          "permuted_anchor_control_mean": 0.02771,
          "random_stiefel_control_mean": 0.0061,
          "lift_over_permuted_diff": 0.07442
        },
        "zy_axes_36train_12heldout": {
          "n_train": 36,
          "n_held_out": 12,
          "train_fit_cosine_mean": 0.80736,
          "held_out_cosine_mean": 0.16611,
          "held_out_cosine_per_item": [
            0.03977,
            0.26032,
            0.25374,
            -0.07342,
            0.37164,
            0.17049,
            -0.12535,
            0.20496,
            0.32475,
            0.30943,
            0.27406,
            -0.01706
          ],
          "permuted_anchor_control_mean": -0.05459,
          "random_stiefel_control_mean": -0.02065,
          "lift_over_permuted_diff": 0.2207
        }
      },
      "lfm25_350m": {
        "all_axes_48train_24heldout": {
          "n_train": 54,
          "n_held_out": 18,
          "train_fit_cosine_mean": 0.6866,
          "held_out_cosine_mean": 0.03443,
          "held_out_cosine_per_item": [
            0.02019,
            0.0991,
            -0.02298,
            0.13554,
            0.01714,
            0.00353,
            0.09128,
            0.06266,
            0.15766,
            -0.05137,
            0.16902,
            -0.16434,
            -0.04845,
            0.0883,
            0.02071,
            -0.00517,
            0.10525,
            -0.05825
          ],
          "permuted_anchor_control_mean": 0.02763,
          "random_stiefel_control_mean": -0.00396,
          "lift_over_permuted_diff": 0.0068
        },
        "zy_axes_36train_12heldout": {
          "n_train": 36,
          "n_held_out": 12,
          "train_fit_cosine_mean": 0.82189,
          "held_out_cosine_mean": 0.05319,
          "held_out_cosine_per_item": [
            0.09053,
            0.24546,
            0.13529,
            -0.14446,
            0.13265,
            -0.04889,
            -0.03344,
            0.0992,
            0.07764,
            0.05359,
            0.10441,
            -0.07375
          ],
          "permuted_anchor_control_mean": -0.01259,
          "random_stiefel_control_mean": 0.00184,
          "lift_over_permuted_diff": 0.06578
        }
      },
      "smollm2_360m": {
        "all_axes_48train_24heldout": {
          "n_train": 54,
          "n_held_out": 18,
          "train_fit_cosine_mean": 0.67353,
          "held_out_cosine_mean": 0.08799,
          "held_out_cosine_per_item": [
            -0.01879,
            -0.04643,
            0.24952,
            0.20392,
            0.03829,
            0.11099,
            0.13074,
            0.20454,
            0.30834,
            -0.12111,
            0.11873,
            0.06035,
            0.00985,
            0.24107,
            0.10029,
            0.02949,
            0.05189,
            -0.08785
          ],
          "permuted_anchor_control_mean": 0.03754,
          "random_stiefel_control_mean": -0.01183,
          "lift_over_permuted_diff": 0.05045
        },
        "zy_axes_36train_12heldout": {
          "n_train": 36,
          "n_held_out": 12,
          "train_fit_cosine_mean": 0.8076,
          "held_out_cosine_mean": 0.10953,
          "held_out_cosine_per_item": [
            0.11974,
            0.3073,
            0.29963,
            -0.18258,
            0.15791,
            0.11663,
            -0.00912,
            0.2425,
            0.18462,
            0.1355,
            0.14052,
            -0.19829
          ],
          "permuted_anchor_control_mean": 0.00934,
          "random_stiefel_control_mean": 0.00217,
          "lift_over_permuted_diff": 0.10019
        }
      },
      "qwen25_0_5b": {
        "all_axes_48train_24heldout": {
          "n_train": 54,
          "n_held_out": 18,
          "train_fit_cosine_mean": 0.67621,
          "held_out_cosine_mean": 0.10059,
          "held_out_cosine_per_item": [
            0.1173,
            -0.05208,
            0.04755,
            0.24092,
            0.20082,
            -0.10392,
            0.10651,
            0.23349,
            0.28548,
            -0.05707,
            0.23975,
            0.08197,
            0.05444,
            0.13496,
            0.04294,
            0.16173,
            0.02198,
            0.0538
          ],
          "permuted_anchor_control_mean": 0.04554,
          "random_stiefel_control_mean": 0.0022,
          "lift_over_permuted_diff": 0.05505
        },
        "zy_axes_36train_12heldout": {
          "n_train": 36,
          "n_held_out": 12,
          "train_fit_cosine_mean": 0.81609,
          "held_out_cosine_mean": 0.12227,
          "held_out_cosine_per_item": [
            0.09052,
            0.30561,
            0.29692,
            -0.10484,
            0.19991,
            0.10572,
            0.04955,
            0.06797,
            0.17342,
            0.16821,
            0.05026,
            0.06398
          ],
          "permuted_anchor_control_mean": -0.01921,
          "random_stiefel_control_mean": -0.00268,
          "lift_over_permuted_diff": 0.14148
        }
      },
      "lfm25_1_2b": {
        "all_axes_48train_24heldout": {
          "n_train": 54,
          "n_held_out": 18,
          "train_fit_cosine_mean": 0.70561,
          "held_out_cosine_mean": 0.04212,
          "held_out_cosine_per_item": [
            -0.16607,
            -0.07683,
            0.10799,
            0.0986,
            0.12504,
            0.05528,
            0.08755,
            -0.03579,
            0.1113,
            0.13671,
            0.1017,
            0.03804,
            -0.09897,
            0.03088,
            0.06654,
            -0.02752,
            0.12166,
            0.08209
          ],
          "permuted_anchor_control_mean": 0.00846,
          "random_stiefel_control_mean": 0.00164,
          "lift_over_permuted_diff": 0.03366
        },
        "zy_axes_36train_12heldout": {
          "n_train": 36,
          "n_held_out": 12,
          "train_fit_cosine_mean": 0.83522,
          "held_out_cosine_mean": 0.0421,
          "held_out_cosine_per_item": [
            0.04102,
            0.02419,
            0.05987,
            0.03453,
            0.07548,
            0.03304,
            -0.02624,
            -0.00016,
            0.12812,
            -0.00652,
            0.07144,
            0.07049
          ],
          "permuted_anchor_control_mean": -0.01365,
          "random_stiefel_control_mean": 0.004,
          "lift_over_permuted_diff": 0.05576
        }
      },
      "lfm3_1_7b": {
        "all_axes_48train_24heldout": {
          "n_train": 54,
          "n_held_out": 18,
          "train_fit_cosine_mean": 0.68828,
          "held_out_cosine_mean": 0.01302,
          "held_out_cosine_per_item": [
            0.09474,
            -0.22641,
            0.35891,
            0.22547,
            -0.34273,
            -0.09015,
            -0.00399,
            -0.12371,
            0.04948,
            -0.15708,
            -0.0664,
            0.1146,
            0.11951,
            0.08001,
            0.05753,
            0.12922,
            0.04915,
            -0.03373
          ],
          "permuted_anchor_control_mean": 0.03165,
          "random_stiefel_control_mean": -0.00386,
          "lift_over_permuted_diff": -0.01863
        },
        "zy_axes_36train_12heldout": {
          "n_train": 36,
          "n_held_out": 12,
          "train_fit_cosine_mean": 0.81012,
          "held_out_cosine_mean": 0.0183,
          "held_out_cosine_per_item": [
            0.00117,
            -0.01212,
            0.05913,
            -0.15575,
            0.0523,
            0.15527,
            0.08678,
            0.07107,
            0.05132,
            0.01906,
            -0.06541,
            -0.04322
          ],
          "permuted_anchor_control_mean": -0.02804,
          "random_stiefel_control_mean": -0.0061,
          "lift_over_permuted_diff": 0.04634
        }
      }
    },
    "layer_anatomy": {
      "smollm2_135m": {
        "architecture_family": "dense_transformer",
        "layers": [
          {
            "layer": 0,
            "depth_frac": 0.0,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.93892,
            "rsa_zy_to_r1_7b_exec": 0.025048
          },
          {
            "layer": 1,
            "depth_frac": 0.0345,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.88009,
            "rsa_zy_to_r1_7b_exec": 0.060168
          },
          {
            "layer": 2,
            "depth_frac": 0.069,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.8429,
            "rsa_zy_to_r1_7b_exec": 0.042296
          },
          {
            "layer": 3,
            "depth_frac": 0.1034,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.82192,
            "rsa_zy_to_r1_7b_exec": 0.040933
          },
          {
            "layer": 4,
            "depth_frac": 0.1379,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.8094,
            "rsa_zy_to_r1_7b_exec": 0.045727
          },
          {
            "layer": 5,
            "depth_frac": 0.1724,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.78818,
            "rsa_zy_to_r1_7b_exec": 0.05189
          },
          {
            "layer": 6,
            "depth_frac": 0.2069,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.77432,
            "rsa_zy_to_r1_7b_exec": 0.079653
          },
          {
            "layer": 7,
            "depth_frac": 0.2414,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.75531,
            "rsa_zy_to_r1_7b_exec": 0.082377
          },
          {
            "layer": 8,
            "depth_frac": 0.2759,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.75278,
            "rsa_zy_to_r1_7b_exec": 0.083419
          },
          {
            "layer": 9,
            "depth_frac": 0.3103,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.76272,
            "rsa_zy_to_r1_7b_exec": 0.074071
          },
          {
            "layer": 10,
            "depth_frac": 0.3448,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.75138,
            "rsa_zy_to_r1_7b_exec": 0.054007
          },
          {
            "layer": 11,
            "depth_frac": 0.3793,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.75564,
            "rsa_zy_to_r1_7b_exec": 0.048554
          },
          {
            "layer": 12,
            "depth_frac": 0.4138,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.73377,
            "rsa_zy_to_r1_7b_exec": 0.063978
          },
          {
            "layer": 13,
            "depth_frac": 0.4483,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.73387,
            "rsa_zy_to_r1_7b_exec": 0.070839
          },
          {
            "layer": 14,
            "depth_frac": 0.4828,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.72399,
            "rsa_zy_to_r1_7b_exec": 0.083846
          },
          {
            "layer": 15,
            "depth_frac": 0.5172,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.70317,
            "rsa_zy_to_r1_7b_exec": 0.080556
          },
          {
            "layer": 16,
            "depth_frac": 0.5517,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.70833,
            "rsa_zy_to_r1_7b_exec": 0.103143
          },
          {
            "layer": 17,
            "depth_frac": 0.5862,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.71179,
            "rsa_zy_to_r1_7b_exec": 0.099134
          },
          {
            "layer": 18,
            "depth_frac": 0.6207,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.71934,
            "rsa_zy_to_r1_7b_exec": 0.085876
          },
          {
            "layer": 19,
            "depth_frac": 0.6552,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.71633,
            "rsa_zy_to_r1_7b_exec": 0.088443
          },
          {
            "layer": 20,
            "depth_frac": 0.6897,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.71161,
            "rsa_zy_to_r1_7b_exec": 0.10446
          },
          {
            "layer": 21,
            "depth_frac": 0.7241,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.66573,
            "rsa_zy_to_r1_7b_exec": 0.100781
          },
          {
            "layer": 22,
            "depth_frac": 0.7586,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.64959,
            "rsa_zy_to_r1_7b_exec": 0.094252
          },
          {
            "layer": 23,
            "depth_frac": 0.7931,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.62053,
            "rsa_zy_to_r1_7b_exec": 0.08082
          },
          {
            "layer": 24,
            "depth_frac": 0.8276,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.61402,
            "rsa_zy_to_r1_7b_exec": 0.099622
          },
          {
            "layer": 25,
            "depth_frac": 0.8621,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.59896,
            "rsa_zy_to_r1_7b_exec": 0.09362
          },
          {
            "layer": 26,
            "depth_frac": 0.8966,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.60934,
            "rsa_zy_to_r1_7b_exec": 0.086544
          },
          {
            "layer": 27,
            "depth_frac": 0.931,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.58961,
            "rsa_zy_to_r1_7b_exec": 0.101972
          },
          {
            "layer": 28,
            "depth_frac": 0.9655,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.58966,
            "rsa_zy_to_r1_7b_exec": 0.103824
          },
          {
            "layer": 29,
            "depth_frac": 1.0,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.58502,
            "rsa_zy_to_r1_7b_exec": 0.086946
          }
        ]
      },
      "lfm25_350m": {
        "architecture_family": "liquid_lfm2_hybrid",
        "layers": [
          {
            "layer": 0,
            "depth_frac": 0.0,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.92546,
            "rsa_zy_to_r1_7b_exec": -0.023438
          },
          {
            "layer": 1,
            "depth_frac": 0.0667,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.93007,
            "rsa_zy_to_r1_7b_exec": -0.036948
          },
          {
            "layer": 2,
            "depth_frac": 0.1333,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.7943,
            "rsa_zy_to_r1_7b_exec": 0.024521
          },
          {
            "layer": 3,
            "depth_frac": 0.2,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.80536,
            "rsa_zy_to_r1_7b_exec": 0.029413
          },
          {
            "layer": 4,
            "depth_frac": 0.2667,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.81492,
            "rsa_zy_to_r1_7b_exec": 0.017806
          },
          {
            "layer": 5,
            "depth_frac": 0.3333,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.74646,
            "rsa_zy_to_r1_7b_exec": 0.086994
          },
          {
            "layer": 6,
            "depth_frac": 0.4,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.74427,
            "rsa_zy_to_r1_7b_exec": 0.084406
          },
          {
            "layer": 7,
            "depth_frac": 0.4667,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.75725,
            "rsa_zy_to_r1_7b_exec": 0.102901
          },
          {
            "layer": 8,
            "depth_frac": 0.5333,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.73847,
            "rsa_zy_to_r1_7b_exec": 0.115481
          },
          {
            "layer": 9,
            "depth_frac": 0.6,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.73727,
            "rsa_zy_to_r1_7b_exec": 0.102025
          },
          {
            "layer": 10,
            "depth_frac": 0.6667,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.72747,
            "rsa_zy_to_r1_7b_exec": 0.103405
          },
          {
            "layer": 11,
            "depth_frac": 0.7333,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.72249,
            "rsa_zy_to_r1_7b_exec": 0.087952
          },
          {
            "layer": 12,
            "depth_frac": 0.8,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.71858,
            "rsa_zy_to_r1_7b_exec": 0.087422
          },
          {
            "layer": 13,
            "depth_frac": 0.8667,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.71501,
            "rsa_zy_to_r1_7b_exec": 0.107152
          },
          {
            "layer": 14,
            "depth_frac": 0.9333,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.67712,
            "rsa_zy_to_r1_7b_exec": 0.132539
          },
          {
            "layer": 15,
            "depth_frac": 1.0,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.68045,
            "rsa_zy_to_r1_7b_exec": 0.123841
          }
        ]
      },
      "lfm25_1_2b": {
        "architecture_family": "liquid_lfm2_hybrid",
        "layers": [
          {
            "layer": 0,
            "depth_frac": 0.0,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.91036,
            "rsa_zy_to_r1_7b_exec": -0.025392
          },
          {
            "layer": 1,
            "depth_frac": 0.0667,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.90195,
            "rsa_zy_to_r1_7b_exec": -0.031633
          },
          {
            "layer": 2,
            "depth_frac": 0.1333,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.78021,
            "rsa_zy_to_r1_7b_exec": 0.062279
          },
          {
            "layer": 3,
            "depth_frac": 0.2,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.77015,
            "rsa_zy_to_r1_7b_exec": 0.063905
          },
          {
            "layer": 4,
            "depth_frac": 0.2667,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.76253,
            "rsa_zy_to_r1_7b_exec": 0.060183
          },
          {
            "layer": 5,
            "depth_frac": 0.3333,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.73678,
            "rsa_zy_to_r1_7b_exec": 0.11767
          },
          {
            "layer": 6,
            "depth_frac": 0.4,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.73285,
            "rsa_zy_to_r1_7b_exec": 0.11682
          },
          {
            "layer": 7,
            "depth_frac": 0.4667,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.73069,
            "rsa_zy_to_r1_7b_exec": 0.106921
          },
          {
            "layer": 8,
            "depth_frac": 0.5333,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.72956,
            "rsa_zy_to_r1_7b_exec": 0.131581
          },
          {
            "layer": 9,
            "depth_frac": 0.6,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.72914,
            "rsa_zy_to_r1_7b_exec": 0.182755
          },
          {
            "layer": 10,
            "depth_frac": 0.6667,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.70911,
            "rsa_zy_to_r1_7b_exec": 0.144828
          },
          {
            "layer": 11,
            "depth_frac": 0.7333,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.71537,
            "rsa_zy_to_r1_7b_exec": 0.14382
          },
          {
            "layer": 12,
            "depth_frac": 0.8,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.65795,
            "rsa_zy_to_r1_7b_exec": 0.17248
          },
          {
            "layer": 13,
            "depth_frac": 0.8667,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.68629,
            "rsa_zy_to_r1_7b_exec": 0.210862
          },
          {
            "layer": 14,
            "depth_frac": 0.9333,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.64998,
            "rsa_zy_to_r1_7b_exec": 0.157834
          },
          {
            "layer": 15,
            "depth_frac": 1.0,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.68259,
            "rsa_zy_to_r1_7b_exec": 0.15376
          }
        ]
      },
      "lfm3_1_7b": {
        "architecture_family": "liquid_lfm3_hybrid",
        "layers": [
          {
            "layer": 0,
            "depth_frac": 0.0,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.87969,
            "rsa_zy_to_r1_7b_exec": -0.013796
          },
          {
            "layer": 1,
            "depth_frac": 0.0435,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.84619,
            "rsa_zy_to_r1_7b_exec": -0.002636
          },
          {
            "layer": 2,
            "depth_frac": 0.087,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.72563,
            "rsa_zy_to_r1_7b_exec": 0.104508
          },
          {
            "layer": 3,
            "depth_frac": 0.1304,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.71698,
            "rsa_zy_to_r1_7b_exec": 0.11354
          },
          {
            "layer": 4,
            "depth_frac": 0.1739,
            "operator_kind": "sliding_attention",
            "zy_energy_share": 0.68425,
            "rsa_zy_to_r1_7b_exec": 0.126342
          },
          {
            "layer": 5,
            "depth_frac": 0.2174,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.68312,
            "rsa_zy_to_r1_7b_exec": 0.133459
          },
          {
            "layer": 6,
            "depth_frac": 0.2609,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.6879,
            "rsa_zy_to_r1_7b_exec": 0.0991
          },
          {
            "layer": 7,
            "depth_frac": 0.3043,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.68582,
            "rsa_zy_to_r1_7b_exec": 0.099775
          },
          {
            "layer": 8,
            "depth_frac": 0.3478,
            "operator_kind": "sliding_attention",
            "zy_energy_share": 0.6823,
            "rsa_zy_to_r1_7b_exec": 0.099727
          },
          {
            "layer": 9,
            "depth_frac": 0.3913,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.68102,
            "rsa_zy_to_r1_7b_exec": 0.093926
          },
          {
            "layer": 10,
            "depth_frac": 0.4348,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.67285,
            "rsa_zy_to_r1_7b_exec": 0.089192
          },
          {
            "layer": 11,
            "depth_frac": 0.4783,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.67575,
            "rsa_zy_to_r1_7b_exec": 0.093941
          },
          {
            "layer": 12,
            "depth_frac": 0.5217,
            "operator_kind": "sliding_attention",
            "zy_energy_share": 0.6857,
            "rsa_zy_to_r1_7b_exec": 0.091024
          },
          {
            "layer": 13,
            "depth_frac": 0.5652,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.6854,
            "rsa_zy_to_r1_7b_exec": 0.08188
          },
          {
            "layer": 14,
            "depth_frac": 0.6087,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.67608,
            "rsa_zy_to_r1_7b_exec": 0.081023
          },
          {
            "layer": 15,
            "depth_frac": 0.6522,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.66975,
            "rsa_zy_to_r1_7b_exec": 0.069273
          },
          {
            "layer": 16,
            "depth_frac": 0.6957,
            "operator_kind": "sliding_attention",
            "zy_energy_share": 0.67071,
            "rsa_zy_to_r1_7b_exec": 0.074304
          },
          {
            "layer": 17,
            "depth_frac": 0.7391,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.66665,
            "rsa_zy_to_r1_7b_exec": 0.073041
          },
          {
            "layer": 18,
            "depth_frac": 0.7826,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.6701,
            "rsa_zy_to_r1_7b_exec": 0.075519
          },
          {
            "layer": 19,
            "depth_frac": 0.8261,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.67346,
            "rsa_zy_to_r1_7b_exec": 0.066939
          },
          {
            "layer": 20,
            "depth_frac": 0.8696,
            "operator_kind": "sliding_attention",
            "zy_energy_share": 0.67433,
            "rsa_zy_to_r1_7b_exec": 0.068285
          },
          {
            "layer": 21,
            "depth_frac": 0.913,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.68187,
            "rsa_zy_to_r1_7b_exec": 0.069965
          },
          {
            "layer": 22,
            "depth_frac": 0.9565,
            "operator_kind": "full_attention",
            "zy_energy_share": 0.66443,
            "rsa_zy_to_r1_7b_exec": 0.103593
          },
          {
            "layer": 23,
            "depth_frac": 1.0,
            "operator_kind": "short_conv",
            "zy_energy_share": 0.66163,
            "rsa_zy_to_r1_7b_exec": 0.085581
          }
        ]
      }
    }
  },
  "exp57_summary": {
    "hardware": {
      "gpu_name": "Tesla T4",
      "torch_version": "2.14.1+cu130"
    },
    "benchmark_design": {
      "n_disjoint_train_repositories": 160,
      "n_sft_training_trajectories": 240,
      "n_held_out_eval_repositories": 120,
      "n_bug_families": 10,
      "grader": "isolated_subprocess_pytest_exit_code_0",
      "max_new_tokens_all_conditions": 384,
      "max_sandbox_turns": 4,
      "matched_lora_steps": 220,
      "matched_lora_rank": 16
    },
    "models": {
      "smollm2_135m": {
        "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "architecture_family": "dense_transformer",
        "hidden_size": 576,
        "peft_target_modules": [
          "down_proj",
          "o_proj",
          "up_proj",
          "gate_proj"
        ],
        "exported_cartridge": {
          "cartridge_name": "smollm2_135m_micro_swe_lora",
          "safetensors_bytes": 7219448,
          "sha256": "927b56871fcde40bf3e9470c13b27c8b56883eba24f1cf9b2f04f00c787b08ea"
        },
        "conditions": {
          "stock_unmodified": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 0,
            "turn1_pass_rate": 0.0,
            "final_pass_count": 0,
            "final_pass_rate": 0.0,
            "mean_turns_used": 3.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 321.67,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "off_by_one_inclusive_span": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "zero_grad_eccs_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 0,
            "turn1_pass_rate": 0.0,
            "final_pass_count": 0,
            "final_pass_rate": 0.0,
            "mean_turns_used": 3.0,
            "interlock_blocks_triggered": 360,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 272.21,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "off_by_one_inclusive_span": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "vanilla_lora_sft": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 120,
            "turn1_pass_rate": 1.0,
            "final_pass_count": 120,
            "final_pass_rate": 1.0,
            "mean_turns_used": 1.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 168.78,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "recursive_dict_deep_merge": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          },
          "eccs_subspace_lora_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 119,
            "turn1_pass_rate": 0.99167,
            "final_pass_count": 119,
            "final_pass_rate": 0.99167,
            "mean_turns_used": 1.017,
            "interlock_blocks_triggered": 3,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 51.92,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 11,
                "total": 12,
                "rate": 0.9167
              },
              "recursive_dict_deep_merge": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          }
        },
        "elapsed_s": 1406.22
      },
      "lfm25_350m": {
        "repo": "LiquidAI/LFM2.5-350M",
        "params_m": 350.0,
        "architecture_family": "liquid_lfm2_hybrid",
        "hidden_size": 1024,
        "peft_target_modules": [
          "w2",
          "out_proj",
          "w3",
          "w1"
        ],
        "exported_cartridge": {
          "cartridge_name": "lfm25_350m_micro_swe_lora",
          "safetensors_bytes": 9716112,
          "sha256": "e054ec63aa692212287639a3942ba527aa911597b08c0f6b5e4fb26ade84f8ec"
        },
        "conditions": {
          "stock_unmodified": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 0,
            "turn1_pass_rate": 0.0,
            "final_pass_count": 0,
            "final_pass_rate": 0.0,
            "mean_turns_used": 3.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 71.58,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "off_by_one_inclusive_span": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "zero_grad_eccs_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 0,
            "turn1_pass_rate": 0.0,
            "final_pass_count": 0,
            "final_pass_rate": 0.0,
            "mean_turns_used": 3.0,
            "interlock_blocks_triggered": 360,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 62.25,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "off_by_one_inclusive_span": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "vanilla_lora_sft": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 120,
            "turn1_pass_rate": 1.0,
            "final_pass_count": 120,
            "final_pass_rate": 1.0,
            "mean_turns_used": 1.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 307.62,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "recursive_dict_deep_merge": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          },
          "eccs_subspace_lora_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 120,
            "turn1_pass_rate": 1.0,
            "final_pass_count": 120,
            "final_pass_rate": 1.0,
            "mean_turns_used": 1.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 241.15,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "recursive_dict_deep_merge": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          }
        },
        "elapsed_s": 289.9
      },
      "smollm2_360m": {
        "repo": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "params_m": 360.0,
        "architecture_family": "dense_transformer",
        "hidden_size": 960,
        "peft_target_modules": [
          "down_proj",
          "o_proj",
          "up_proj",
          "gate_proj"
        ],
        "exported_cartridge": null,
        "conditions": {
          "stock_unmodified": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 0,
            "turn1_pass_rate": 0.0,
            "final_pass_count": 0,
            "final_pass_rate": 0.0,
            "mean_turns_used": 3.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 297.01,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "off_by_one_inclusive_span": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "zero_grad_eccs_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 0,
            "turn1_pass_rate": 0.0,
            "final_pass_count": 0,
            "final_pass_rate": 0.0,
            "mean_turns_used": 3.0,
            "interlock_blocks_triggered": 360,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 254.9,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "off_by_one_inclusive_span": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "vanilla_lora_sft": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 120,
            "turn1_pass_rate": 1.0,
            "final_pass_count": 120,
            "final_pass_rate": 1.0,
            "mean_turns_used": 1.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 156.27,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "recursive_dict_deep_merge": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          },
          "eccs_subspace_lora_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 120,
            "turn1_pass_rate": 1.0,
            "final_pass_count": 120,
            "final_pass_rate": 1.0,
            "mean_turns_used": 1.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 123.42,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "recursive_dict_deep_merge": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          }
        },
        "elapsed_s": 1495.35
      },
      "qwen25_0_5b": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "architecture_family": "dense_transformer",
        "hidden_size": 896,
        "peft_target_modules": [
          "down_proj",
          "o_proj",
          "up_proj",
          "gate_proj"
        ],
        "exported_cartridge": {
          "cartridge_name": "qwen0_5b_micro_swe_lora",
          "safetensors_bytes": 14672208,
          "sha256": "443f11d27318bc860d334fed61169560e098dc4b6a9aee21575e1ecf2c021210"
        },
        "conditions": {
          "stock_unmodified": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 0,
            "turn1_pass_rate": 0.0,
            "final_pass_count": 0,
            "final_pass_rate": 0.0,
            "mean_turns_used": 3.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 369.5,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "off_by_one_inclusive_span": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "zero_grad_eccs_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 0,
            "turn1_pass_rate": 0.0,
            "final_pass_count": 0,
            "final_pass_rate": 0.0,
            "mean_turns_used": 3.0,
            "interlock_blocks_triggered": 360,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 86.56,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "off_by_one_inclusive_span": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "vanilla_lora_sft": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 120,
            "turn1_pass_rate": 1.0,
            "final_pass_count": 120,
            "final_pass_rate": 1.0,
            "mean_turns_used": 1.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 185.37,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "recursive_dict_deep_merge": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          },
          "eccs_subspace_lora_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 120,
            "turn1_pass_rate": 1.0,
            "final_pass_count": 120,
            "final_pass_rate": 1.0,
            "mean_turns_used": 1.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 145.88,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "recursive_dict_deep_merge": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          }
        },
        "elapsed_s": 961.22
      },
      "lfm25_1_2b": {
        "repo": "LiquidAI/LFM2.5-1.2B-Instruct",
        "params_m": 1170.0,
        "architecture_family": "liquid_lfm2_hybrid",
        "hidden_size": 2048,
        "peft_target_modules": [
          "w2",
          "out_proj",
          "w3",
          "w1"
        ],
        "exported_cartridge": null,
        "conditions": {
          "stock_unmodified": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 5,
            "turn1_pass_rate": 0.04167,
            "final_pass_count": 7,
            "final_pass_rate": 0.05833,
            "mean_turns_used": 2.9,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 436.14,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 6,
                "total": 12,
                "rate": 0.5
              },
              "off_by_one_inclusive_span": {
                "solved": 1,
                "total": 12,
                "rate": 0.0833
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "zero_grad_eccs_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 0,
            "turn1_pass_rate": 0.0,
            "final_pass_count": 0,
            "final_pass_rate": 0.0,
            "mean_turns_used": 3.0,
            "interlock_blocks_triggered": 324,
            "sandbox_reverts_triggered": 36,
            "mean_tok_per_sec": 189.0,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "falsy_zero_config_override": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "float_sum_tolerance_check": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "mutable_default_accumulator": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "off_by_one_inclusive_span": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              }
            }
          },
          "vanilla_lora_sft": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 108,
            "turn1_pass_rate": 0.9,
            "final_pass_count": 108,
            "final_pass_rate": 0.9,
            "mean_turns_used": 1.2,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 214.94,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "recursive_dict_deep_merge": {
                "solved": 0,
                "total": 12,
                "rate": 0.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          },
          "eccs_subspace_lora_3loop_interlock": {
            "n_tasks": 120,
            "max_turns": 3,
            "turn1_pass_count": 120,
            "turn1_pass_rate": 1.0,
            "final_pass_count": 120,
            "final_pass_rate": 1.0,
            "mean_turns_used": 1.0,
            "interlock_blocks_triggered": 0,
            "sandbox_reverts_triggered": 0,
            "mean_tok_per_sec": 201.68,
            "per_family_pass_rate": {
              "dag_cycle_detection": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "falsy_zero_config_override": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "float_sum_tolerance_check": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "lstrip_charset_vs_removeprefix": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "mutable_default_accumulator": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "off_by_one_inclusive_span": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "paired_sort_weighted_threshold": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "recursive_dict_deep_merge": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "shallow_dict_override_aliasing": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              },
              "ttl_cache_expiry_and_isolation": {
                "solved": 12,
                "total": 12,
                "rate": 1.0
              }
            }
          }
        },
        "elapsed_s": 1029.16
      }
    },
    "flagship_transcripts": [
      {
        "model_key": "smollm2_135m",
        "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "task_id": "eval_held_out_fam00_v100_dataset_attrs",
        "bug_family": "shallow_dict_override_aliasing",
        "module_filename": "dataset_attrs_0_100.py",
        "issue_brief": "Bug in `dataset_attrs_0_100.py`: `merge_attrs_override(records)` returns aliased dicts/nested containers so mutating the returned dict or its nested dict/list mutates `records[0]` in place (analogous to xarray combine_attrs='override').",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 146,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 580.57,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.03s",
            "patched_code": "def merge_attrs_override(records, copy_nested=False):\n    \"\"\"Merge metadata dicts using override mode without mutating caller inputs.\"\"\"\n    if not records:\n        return {}\n    merged_meta = {rk: ( dict(rv) if isinstance(rv, dict) else list(rv) if isinstance(rv, list) else rv ) for rk, rv in records[0].items()}\n    merged_meta['schema_ver'] = 5\n    return merged_meta\n"
          }
        ]
      },
      {
        "model_key": "smollm2_135m",
        "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "task_id": "eval_held_out_fam01_v100_dataset_attrs",
        "bug_family": "off_by_one_inclusive_span",
        "module_filename": "dataset_attrs_1_100.py",
        "issue_brief": "Bug in `dataset_attrs_1_100.py`: `extract_inclusive_attrs` drops the upper boundary element on inclusive `[start_idx, end_idx]` queries.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 130,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 732.15,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def extract_inclusive_attrs(seq, start_idx, end_idx):\n    \"\"\"Return non-None items from inclusive index range [start_idx, end_idx].\"\"\"\n    if start_idx < 0 or end_idx < start_idx:\n        raise ValueError('invalid bounds')\n    return [val for val in seq[start_idx : end_idx + 1] if val is not None]\n"
          }
        ]
      },
      {
        "model_key": "smollm2_135m",
        "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "task_id": "eval_held_out_fam02_v100_dataset_attrs",
        "bug_family": "mutable_default_accumulator",
        "module_filename": "dataset_attrs_2_100.py",
        "issue_brief": "Bug in `dataset_attrs_2_100.py`: `append_dim_key_event` leaks events across independent calls when `history` is omitted.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 106,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 732.59,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def append_dim_key_event(event_id, weight=5, history=None):\n    \"\"\"Append normalized event tuple to caller history or a fresh list.\"\"\"\n    target = [] if history is None else history\n    target.append((str(event_id).strip(), int(weight)))\n    return target\n"
          }
        ]
      },
      {
        "model_key": "lfm25_350m",
        "repo": "LiquidAI/LFM2.5-350M",
        "params_m": 350.0,
        "task_id": "eval_held_out_fam00_v100_dataset_attrs",
        "bug_family": "shallow_dict_override_aliasing",
        "module_filename": "dataset_attrs_0_100.py",
        "issue_brief": "Bug in `dataset_attrs_0_100.py`: `merge_attrs_override(records)` returns aliased dicts/nested containers so mutating the returned dict or its nested dict/list mutates `records[0]` in place (analogous to xarray combine_attrs='override').",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 145,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 743.23,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def merge_attrs_override(records, copy_nested=False):\n    \"\"\"Merge metadata dicts using override mode without mutating caller inputs.\"\"\"\n    if not records:\n        return {}\n    merged_meta = {rk: ( dict(rv) if isinstance(rv, dict) else list(rv) if isinstance(rv, list) else rv ) for rk, rv in records[0].items()}\n    merged_meta['schema_ver'] = 5\n    return merged_meta\n"
          }
        ]
      },
      {
        "model_key": "lfm25_350m",
        "repo": "LiquidAI/LFM2.5-350M",
        "params_m": 350.0,
        "task_id": "eval_held_out_fam01_v100_dataset_attrs",
        "bug_family": "off_by_one_inclusive_span",
        "module_filename": "dataset_attrs_1_100.py",
        "issue_brief": "Bug in `dataset_attrs_1_100.py`: `extract_inclusive_attrs` drops the upper boundary element on inclusive `[start_idx, end_idx]` queries.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 123,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 740.05,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def extract_inclusive_attrs(seq, start_idx, end_idx):\n    \"\"\"Return non-None items from inclusive index range [start_idx, end_idx].\"\"\"\n    if start_idx < 0 or end_idx < start_idx:\n        raise ValueError('invalid bounds')\n    return [val for val in seq[start_idx : end_idx + 1] if val is not None]\n"
          }
        ]
      },
      {
        "model_key": "lfm25_350m",
        "repo": "LiquidAI/LFM2.5-350M",
        "params_m": 350.0,
        "task_id": "eval_held_out_fam02_v100_dataset_attrs",
        "bug_family": "mutable_default_accumulator",
        "module_filename": "dataset_attrs_2_100.py",
        "issue_brief": "Bug in `dataset_attrs_2_100.py`: `append_dim_key_event` leaks events across independent calls when `history` is omitted.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 92,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 647.47,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.03s",
            "patched_code": "def append_dim_key_event(event_id, weight=5, history=None):\n    \"\"\"Append normalized event tuple to caller history or a fresh list.\"\"\"\n    target = [] if history is None else history\n    target.append((str(event_id).strip(), int(weight)))\n    return target\n"
          }
        ]
      },
      {
        "model_key": "smollm2_360m",
        "repo": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "params_m": 360.0,
        "task_id": "eval_held_out_fam00_v100_dataset_attrs",
        "bug_family": "shallow_dict_override_aliasing",
        "module_filename": "dataset_attrs_0_100.py",
        "issue_brief": "Bug in `dataset_attrs_0_100.py`: `merge_attrs_override(records)` returns aliased dicts/nested containers so mutating the returned dict or its nested dict/list mutates `records[0]` in place (analogous to xarray combine_attrs='override').",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 146,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 698.01,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def merge_attrs_override(records, copy_nested=False):\n    \"\"\"Merge metadata dicts using override mode without mutating caller inputs.\"\"\"\n    if not records:\n        return {}\n    merged_meta = {rk: ( dict(rv) if isinstance(rv, dict) else list(rv) if isinstance(rv, list) else rv ) for rk, rv in records[0].items()}\n    merged_meta['schema_ver'] = 5\n    return merged_meta\n"
          }
        ]
      },
      {
        "model_key": "smollm2_360m",
        "repo": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "params_m": 360.0,
        "task_id": "eval_held_out_fam01_v100_dataset_attrs",
        "bug_family": "off_by_one_inclusive_span",
        "module_filename": "dataset_attrs_1_100.py",
        "issue_brief": "Bug in `dataset_attrs_1_100.py`: `extract_inclusive_attrs` drops the upper boundary element on inclusive `[start_idx, end_idx]` queries.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 130,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 551.17,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def extract_inclusive_attrs(seq, start_idx, end_idx):\n    \"\"\"Return non-None items from inclusive index range [start_idx, end_idx].\"\"\"\n    if start_idx < 0 or end_idx < start_idx:\n        raise ValueError('invalid bounds')\n    return [val for val in seq[start_idx : end_idx + 1] if val is not None]\n"
          }
        ]
      },
      {
        "model_key": "smollm2_360m",
        "repo": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "params_m": 360.0,
        "task_id": "eval_held_out_fam02_v100_dataset_attrs",
        "bug_family": "mutable_default_accumulator",
        "module_filename": "dataset_attrs_2_100.py",
        "issue_brief": "Bug in `dataset_attrs_2_100.py`: `append_dim_key_event` leaks events across independent calls when `history` is omitted.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 106,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 754.41,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def append_dim_key_event(event_id, weight=5, history=None):\n    \"\"\"Append normalized event tuple to caller history or a fresh list.\"\"\"\n    target = [] if history is None else history\n    target.append((str(event_id).strip(), int(weight)))\n    return target\n"
          }
        ]
      },
      {
        "model_key": "qwen25_0_5b",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "task_id": "eval_held_out_fam00_v100_dataset_attrs",
        "bug_family": "shallow_dict_override_aliasing",
        "module_filename": "dataset_attrs_0_100.py",
        "issue_brief": "Bug in `dataset_attrs_0_100.py`: `merge_attrs_override(records)` returns aliased dicts/nested containers so mutating the returned dict or its nested dict/list mutates `records[0]` in place (analogous to xarray combine_attrs='override').",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 117,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 701.17,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def merge_attrs_override(records, copy_nested=False):\n    \"\"\"Merge metadata dicts using override mode without mutating caller inputs.\"\"\"\n    if not records:\n        return {}\n    merged_meta = {rk: ( dict(rv) if isinstance(rv, dict) else list(rv) if isinstance(rv, list) else rv ) for rk, rv in records[0].items()}\n    merged_meta['schema_ver'] = 5\n    return merged_meta\n"
          }
        ]
      },
      {
        "model_key": "qwen25_0_5b",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "task_id": "eval_held_out_fam01_v100_dataset_attrs",
        "bug_family": "off_by_one_inclusive_span",
        "module_filename": "dataset_attrs_1_100.py",
        "issue_brief": "Bug in `dataset_attrs_1_100.py`: `extract_inclusive_attrs` drops the upper boundary element on inclusive `[start_idx, end_idx]` queries.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 105,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 764.31,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def extract_inclusive_attrs(seq, start_idx, end_idx):\n    \"\"\"Return non-None items from inclusive index range [start_idx, end_idx].\"\"\"\n    if start_idx < 0 or end_idx < start_idx:\n        raise ValueError('invalid bounds')\n    return [val for val in seq[start_idx : end_idx + 1] if val is not None]\n"
          }
        ]
      },
      {
        "model_key": "qwen25_0_5b",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "task_id": "eval_held_out_fam02_v100_dataset_attrs",
        "bug_family": "mutable_default_accumulator",
        "module_filename": "dataset_attrs_2_100.py",
        "issue_brief": "Bug in `dataset_attrs_2_100.py`: `append_dim_key_event` leaks events across independent calls when `history` is omitted.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 84,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 628.9,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def append_dim_key_event(event_id, weight=5, history=None):\n    \"\"\"Append normalized event tuple to caller history or a fresh list.\"\"\"\n    target = [] if history is None else history\n    target.append((str(event_id).strip(), int(weight)))\n    return target\n"
          }
        ]
      },
      {
        "model_key": "lfm25_1_2b",
        "repo": "LiquidAI/LFM2.5-1.2B-Instruct",
        "params_m": 1170.0,
        "task_id": "eval_held_out_fam00_v100_dataset_attrs",
        "bug_family": "shallow_dict_override_aliasing",
        "module_filename": "dataset_attrs_0_100.py",
        "issue_brief": "Bug in `dataset_attrs_0_100.py`: `merge_attrs_override(records)` returns aliased dicts/nested containers so mutating the returned dict or its nested dict/list mutates `records[0]` in place (analogous to xarray combine_attrs='override').",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 142,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 1134.47,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def merge_attrs_override(records, copy_nested=False):\n    \"\"\"Merge metadata dicts using override mode without mutating caller inputs.\"\"\"\n    if not records:\n        return {}\n    merged_meta = {rk: ( dict(rv) if isinstance(rv, dict) else list(rv) if isinstance(rv, list) else rv ) for rk, rv in records[0].items()}\n    merged_meta['schema_ver'] = 5\n    return merged_meta\n"
          }
        ]
      },
      {
        "model_key": "lfm25_1_2b",
        "repo": "LiquidAI/LFM2.5-1.2B-Instruct",
        "params_m": 1170.0,
        "task_id": "eval_held_out_fam01_v100_dataset_attrs",
        "bug_family": "off_by_one_inclusive_span",
        "module_filename": "dataset_attrs_1_100.py",
        "issue_brief": "Bug in `dataset_attrs_1_100.py`: `extract_inclusive_attrs` drops the upper boundary element on inclusive `[start_idx, end_idx]` queries.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 120,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 1109.85,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def extract_inclusive_attrs(seq, start_idx, end_idx):\n    \"\"\"Return non-None items from inclusive index range [start_idx, end_idx].\"\"\"\n    if start_idx < 0 or end_idx < start_idx:\n        raise ValueError('invalid bounds')\n    return [val for val in seq[start_idx : end_idx + 1] if val is not None]\n"
          }
        ]
      },
      {
        "model_key": "lfm25_1_2b",
        "repo": "LiquidAI/LFM2.5-1.2B-Instruct",
        "params_m": 1170.0,
        "task_id": "eval_held_out_fam02_v100_dataset_attrs",
        "bug_family": "mutable_default_accumulator",
        "module_filename": "dataset_attrs_2_100.py",
        "issue_brief": "Bug in `dataset_attrs_2_100.py`: `append_dim_key_event` leaks events across independent calls when `history` is omitted.",
        "solved": true,
        "turns_taken": 1,
        "turns": [
          {
            "turn": 1,
            "tokens": 89,
            "interlock_blocked": false,
            "pytest_passed": true,
            "pytest_ms": 1090.69,
            "pytest_tail": "..                                                                       [100%]\n2 passed in 0.02s",
            "patched_code": "def append_dim_key_event(event_id, weight=5, history=None):\n    \"\"\"Append normalized event tuple to caller history or a fresh list.\"\"\"\n    target = [] if history is None else history\n    target.append((str(event_id).strip(), int(weight)))\n    return target\n"
          }
        ]
      }
    ]
  },
  "exp58_summary": {
    "hardware": {
      "gpu_name": "Tesla T4",
      "torch_version": "2.14.1+cu130"
    },
    "benchmark_design": {
      "n_disjoint_train_specs": 180,
      "n_held_out_eval_specs": 120,
      "n_industrial_archetypes": 8,
      "edits_allowed": 0,
      "max_new_tokens_all_conditions": 1184,
      "matched_lora_steps": 340,
      "matched_lora_rank": 12,
      "explicit_schema_given_to_all_baselines": true
    },
    "models": {
      "smollm2_135m": {
        "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "architecture_family": "dense_transformer",
        "hidden_size": 576,
        "peft_target_modules": [
          "down_proj",
          "o_proj",
          "up_proj",
          "gate_proj"
        ],
        "exported_cartridge": {
          "cartridge_name": "smollm2_135m_zcad_edits0_lora",
          "safetensors_bytes": 5422336,
          "sha256": "acaf38db29a0476e1b646a61ff7d1815067fd42747b964f8553b7d008bb1d769"
        },
        "conditions": {
          "stock_schema_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 0,
            "structural_precheck_pass_rate": 0.0,
            "mean_generated_tokens": 1184.0,
            "mean_tok_per_sec": 279.68,
            "webgl2_verified_edits0_pass_count": 0,
            "webgl2_verified_edits0_pass_rate": 0.0,
            "webgl2_wilson_ci95": [
              0.0,
              0.03102
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.0,
              "non_degenerate_3d_hierarchy": 0.0,
              "pbr_materials_and_lights": 0.0,
              "spec_constraint_fidelity": 0.0,
              "kinematic_articulation_ok": 0.0,
              "visual_render_contrast": 0.0
            },
            "webgl2_mean_mesh_count": 0.0,
            "webgl2_mean_triangle_count": 0.0
          },
          "vanilla_sft_no_header_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 82,
            "structural_precheck_pass_rate": 0.68333,
            "mean_generated_tokens": 890.5,
            "mean_tok_per_sec": 124.33,
            "webgl2_verified_edits0_pass_count": 47,
            "webgl2_verified_edits0_pass_rate": 0.39167,
            "webgl2_wilson_ci95": [
              0.30899,
              0.48106
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.71667,
              "non_degenerate_3d_hierarchy": 0.84167,
              "pbr_materials_and_lights": 1.0,
              "spec_constraint_fidelity": 0.68333,
              "kinematic_articulation_ok": 0.65833,
              "visual_render_contrast": 0.71667
            },
            "webgl2_mean_mesh_count": 11.33,
            "webgl2_mean_triangle_count": 776.0
          },
          "eccs_zcad_subspace_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 102,
            "structural_precheck_pass_rate": 0.85,
            "mean_generated_tokens": 916.2,
            "mean_tok_per_sec": 114.24,
            "webgl2_verified_edits0_pass_count": 89,
            "webgl2_verified_edits0_pass_rate": 0.74167,
            "webgl2_wilson_ci95": [
              0.65671,
              0.81163
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.85,
              "non_degenerate_3d_hierarchy": 0.98333,
              "pbr_materials_and_lights": 0.9,
              "spec_constraint_fidelity": 1.0,
              "kinematic_articulation_ok": 0.84167,
              "visual_render_contrast": 0.85
            },
            "webgl2_mean_mesh_count": 11.38,
            "webgl2_mean_triangle_count": 816.8
          }
        },
        "elapsed_s": 2477.67
      },
      "qwen25_0_5b": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "architecture_family": "dense_transformer",
        "hidden_size": 896,
        "peft_target_modules": [
          "down_proj",
          "o_proj",
          "up_proj",
          "gate_proj"
        ],
        "exported_cartridge": {
          "cartridge_name": "qwen0_5b_zcad_edits0_lora",
          "safetensors_bytes": 11010320,
          "sha256": "15164a34a045fc7d5ff3ac599f0744603a7c66b678661eeff82775581c581d6c"
        },
        "conditions": {
          "stock_schema_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 0,
            "structural_precheck_pass_rate": 0.0,
            "mean_generated_tokens": 1183.1,
            "mean_tok_per_sec": 326.47,
            "webgl2_verified_edits0_pass_count": 0,
            "webgl2_verified_edits0_pass_rate": 0.0,
            "webgl2_wilson_ci95": [
              0.0,
              0.03102
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.0,
              "non_degenerate_3d_hierarchy": 0.0,
              "pbr_materials_and_lights": 0.0,
              "spec_constraint_fidelity": 0.075,
              "kinematic_articulation_ok": 0.0,
              "visual_render_contrast": 0.0
            },
            "webgl2_mean_mesh_count": 0.0,
            "webgl2_mean_triangle_count": 0.0
          },
          "vanilla_sft_no_header_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 117,
            "structural_precheck_pass_rate": 0.975,
            "mean_generated_tokens": 746.3,
            "mean_tok_per_sec": 158.25,
            "webgl2_verified_edits0_pass_count": 81,
            "webgl2_verified_edits0_pass_rate": 0.675,
            "webgl2_wilson_ci95": [
              0.5869,
              0.75224
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.95,
              "non_degenerate_3d_hierarchy": 1.0,
              "pbr_materials_and_lights": 1.0,
              "spec_constraint_fidelity": 0.725,
              "kinematic_articulation_ok": 0.91667,
              "visual_render_contrast": 0.95833
            },
            "webgl2_mean_mesh_count": 11.66,
            "webgl2_mean_triangle_count": 759.3
          },
          "eccs_zcad_subspace_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 117,
            "structural_precheck_pass_rate": 0.975,
            "mean_generated_tokens": 812.5,
            "mean_tok_per_sec": 150.67,
            "webgl2_verified_edits0_pass_count": 116,
            "webgl2_verified_edits0_pass_rate": 0.96667,
            "webgl2_wilson_ci95": [
              0.91742,
              0.98696
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.975,
              "non_degenerate_3d_hierarchy": 1.0,
              "pbr_materials_and_lights": 1.0,
              "spec_constraint_fidelity": 1.0,
              "kinematic_articulation_ok": 0.96667,
              "visual_render_contrast": 0.975
            },
            "webgl2_mean_mesh_count": 11.99,
            "webgl2_mean_triangle_count": 748.8
          }
        },
        "elapsed_s": 1948.43
      },
      "lfm25_1_2b": {
        "repo": "LiquidAI/LFM2.5-1.2B-Instruct",
        "params_m": 1170.0,
        "architecture_family": "liquid_lfm2_hybrid",
        "hidden_size": 2048,
        "peft_target_modules": [
          "w2",
          "out_proj",
          "w3",
          "w1"
        ],
        "exported_cartridge": {
          "cartridge_name": "lfm25_1_2b_zcad_edits0_lora",
          "safetensors_bytes": 13386232,
          "sha256": "b03568142f26d829e8e13e58be5cecbe1ba24981be3c12227561bdbb5c0f8ebe"
        },
        "conditions": {
          "stock_schema_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 0,
            "structural_precheck_pass_rate": 0.0,
            "mean_generated_tokens": 1054.3,
            "mean_tok_per_sec": 298.34,
            "webgl2_verified_edits0_pass_count": 0,
            "webgl2_verified_edits0_pass_rate": 0.0,
            "webgl2_wilson_ci95": [
              0.0,
              0.03102
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.0,
              "non_degenerate_3d_hierarchy": 0.0,
              "pbr_materials_and_lights": 0.0,
              "spec_constraint_fidelity": 0.00833,
              "kinematic_articulation_ok": 0.0,
              "visual_render_contrast": 0.0
            },
            "webgl2_mean_mesh_count": 0.0,
            "webgl2_mean_triangle_count": 0.0
          },
          "vanilla_sft_no_header_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 115,
            "structural_precheck_pass_rate": 0.95833,
            "mean_generated_tokens": 727.9,
            "mean_tok_per_sec": 178.74,
            "webgl2_verified_edits0_pass_count": 85,
            "webgl2_verified_edits0_pass_rate": 0.70833,
            "webgl2_wilson_ci95": [
              0.62156,
              0.78218
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.975,
              "non_degenerate_3d_hierarchy": 0.99167,
              "pbr_materials_and_lights": 1.0,
              "spec_constraint_fidelity": 0.725,
              "kinematic_articulation_ok": 0.95,
              "visual_render_contrast": 0.975
            },
            "webgl2_mean_mesh_count": 11.93,
            "webgl2_mean_triangle_count": 752.2
          },
          "eccs_zcad_subspace_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 0,
            "structural_precheck_pass_rate": 0.0,
            "mean_generated_tokens": 1012.6,
            "mean_tok_per_sec": 159.16,
            "webgl2_verified_edits0_pass_count": 1,
            "webgl2_verified_edits0_pass_rate": 0.00833,
            "webgl2_wilson_ci95": [
              0.00147,
              0.0457
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.01667,
              "non_degenerate_3d_hierarchy": 0.28333,
              "pbr_materials_and_lights": 0.28333,
              "spec_constraint_fidelity": 0.5,
              "kinematic_articulation_ok": 0.00833,
              "visual_render_contrast": 0.01667
            },
            "webgl2_mean_mesh_count": 4.75,
            "webgl2_mean_triangle_count": 124.1
          }
        },
        "elapsed_s": 2323.85
      },
      "lfm3_1_7b": {
        "repo": "LiquidAI/LFM3-1.7B",
        "params_m": 1720.0,
        "architecture_family": "liquid_lfm3_hybrid",
        "hidden_size": 2048,
        "peft_target_modules": [
          "w2",
          "o_proj",
          "out_proj",
          "w3"
        ],
        "exported_cartridge": {
          "cartridge_name": "lfm3_1_7b_zcad_edits0_lora",
          "safetensors_bytes": 13584952,
          "sha256": "485a45afd5588e7e2aeb8905de3fbda355322f5a341b628bb03762e234317d3e"
        },
        "conditions": {
          "stock_schema_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 0,
            "structural_precheck_pass_rate": 0.0,
            "mean_generated_tokens": 1022.2,
            "mean_tok_per_sec": 135.99,
            "webgl2_verified_edits0_pass_count": 0,
            "webgl2_verified_edits0_pass_rate": 0.0,
            "webgl2_wilson_ci95": [
              0.0,
              0.03102
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.0,
              "non_degenerate_3d_hierarchy": 0.0,
              "pbr_materials_and_lights": 0.0,
              "spec_constraint_fidelity": 0.0,
              "kinematic_articulation_ok": 0.0,
              "visual_render_contrast": 0.0
            },
            "webgl2_mean_mesh_count": 0.0,
            "webgl2_mean_triangle_count": 0.0
          },
          "vanilla_sft_no_header_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 0,
            "structural_precheck_pass_rate": 0.0,
            "mean_generated_tokens": 1255.3,
            "mean_tok_per_sec": 117.69,
            "webgl2_verified_edits0_pass_count": 0,
            "webgl2_verified_edits0_pass_rate": 0.0,
            "webgl2_wilson_ci95": [
              0.0,
              0.03102
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.0,
              "non_degenerate_3d_hierarchy": 0.0,
              "pbr_materials_and_lights": 0.0,
              "spec_constraint_fidelity": 0.0,
              "kinematic_articulation_ok": 0.0,
              "visual_render_contrast": 0.0
            },
            "webgl2_mean_mesh_count": 0.0,
            "webgl2_mean_triangle_count": 0.0
          },
          "eccs_zcad_subspace_edits0": {
            "n_specs": 120,
            "edits_allowed": 0,
            "structural_precheck_pass_count": 0,
            "structural_precheck_pass_rate": 0.0,
            "mean_generated_tokens": 1037.1,
            "mean_tok_per_sec": 89.98,
            "webgl2_verified_edits0_pass_count": 0,
            "webgl2_verified_edits0_pass_rate": 0.0,
            "webgl2_wilson_ci95": [
              0.0,
              0.03102
            ],
            "webgl2_criteria_rates": {
              "zero_js_webgl_errors": 0.0,
              "non_degenerate_3d_hierarchy": 0.0,
              "pbr_materials_and_lights": 0.0,
              "spec_constraint_fidelity": 0.0,
              "kinematic_articulation_ok": 0.0,
              "visual_render_contrast": 0.0
            },
            "webgl2_mean_mesh_count": 0.0,
            "webgl2_mean_triangle_count": 0.0
          }
        },
        "elapsed_s": 4342.92
      }
    },
    "gallery_scenes": [
      {
        "slug": "smollm2_135m_eval_held_out_zcad_501_coaxial_mars_drone",
        "model_key": "smollm2_135m",
        "model_repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "smollm2_135m_zcad_edits0_lora",
          "safetensors_bytes": 5422336,
          "sha256": "acaf38db29a0476e1b646a61ff7d1815067fd42747b964f8553b7d008bb1d769"
        },
        "spec_id": "eval_held_out_zcad_501_coaxial_mars_drone",
        "title": "Chronos Epicyclic Drive Mk-502",
        "archetype": "coaxial_mars_drone",
        "accent": "vermilion",
        "dims_mm": [
          12.4,
          18.3,
          4.9
        ],
        "tokens": 847,
        "tok_per_sec": 104.06,
        "edits": 0,
        "mesh_count": 9,
        "triangle_count": 596,
        "stl_facets": 108,
        "think_header": "<think>{Z-CAD/1.0|ARCH:coaxial_mars_drone|DIM:12.4x18.3x4.9|MAT:anodized_black+brass_gold+vermilion|PARTS:12|JOINT:coaxial_counter@360deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_1999_07_10_00_14_30\",title:\"Chronos Epicyclic Drive Mk-502\",archetype:\"coaxial_mars_drone\",dims_mm:[12.4,18.3,4.9],joint_kind:\"coaxial_counter\",joint_deg:360,materials:{primary:{hex:0x9aa3ad,m:0.88,r:0.22,e:0},secondary:{hex:0xd4a438,m:0.92,r:0.18,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['cyl',[1.06,0.18,28],[0.0,-0.54,0.0],'primary','base'],\n['cyl',[0.72,0.12,24],[0.0,-0.34,0.0],'secondary','yaw'],\n['cyl',[0.43,1.15,20],[0.0,-0.13,0.0],'accent','yaw',[0.0,-0.13,0.0],[0.0,0.0,1.57]],\n['box',[0.29,0.59,0.34],[-0.34,0.13,0.0],'primary','lid',[0.0,-0.13,0.0]],\n['box',[0.29,0.59,0.34],[0.34,0.13,0.0],'primary','lid',[0.0,-0.13,0.0]],\n['cyl',[0.38,1.06,20],[0.0,0.44,0.0],'accent','lid',[0.0,-0.13,0.0],[0.0,0.0,1.57]],\n['cyl',[0.48,1.46,24],[0.0,0.44,0.38],'secondary','lid',[0.0,-0.13,0.0],[1.57,0.0,0.0]],\n['cyl',[0.41,0.18,24],[0.0,0.44,1.18],'optic','lid',[0.0,-0.13,0.0],[1.57,0.0,0.0]],\n['box',[0.43,0.13,0.67],[0.0,0.64,0.34],'glass','lid',[0.0,-0.13,0.0]]\n]};",
        "html_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_501_coaxial_mars_drone.html",
        "stl_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_501_coaxial_mars_drone.stl",
        "stock_baseline_excerpt": "`<!DOCTYPE html>\n<html>\n<head>\n\t<title>Chronos Epicyclic Drive Mk-502</title>\n\t<meta charset=\"utf-8\">\n\t<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootstrap.min.css\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootstrap.css\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootstrap.css\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootst",
        "stock_baseline_tokens": 1184
      },
      {
        "slug": "smollm2_135m_eval_held_out_zcad_502_tourbillon_escapement",
        "model_key": "smollm2_135m",
        "model_repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "smollm2_135m_zcad_edits0_lora",
          "safetensors_bytes": 5422336,
          "sha256": "acaf38db29a0476e1b646a61ff7d1815067fd42747b964f8553b7d008bb1d769"
        },
        "spec_id": "eval_held_out_zcad_502_tourbillon_escapement",
        "title": "Chronos Epicyclic Drive Mk-503",
        "archetype": "tourbillon_escapement",
        "accent": "vermilion",
        "dims_mm": [
          13.8,
          11.8,
          4.0
        ],
        "tokens": 1011,
        "tok_per_sec": 124.21,
        "edits": 0,
        "mesh_count": 14,
        "triangle_count": 1492,
        "stl_facets": 168,
        "think_header": "<think>{Z-CAD/1.0|ARCH:tourbillon_escapement|DIM:13.8x11.8x4.0|MAT:anodized_black+brass_gold+vermilion|PARTS:13|JOINT:planetary_spin@180deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_102_tourbillon_escapement\",title:\"Chronos Epicyclic Drive Mk-503\",archetype:\"tourbillon_escapement\",dims_mm:[13.8,11.8,4.0],joint_kind:\"planetary_spin\",joint_deg:180,materials:{primary:{hex:0x9aa3ad,m:0.88,r:0.22,e:0},secondary:{hex:0xd4a438,m:0.92,r:0.18,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['torus',[1.15,0.15,28],[0.0,0.0,0.0],'primary','base'],\n['cyl',[1.06,0.1,28],[0.0,-0.14,0.0],'secondary','base'],\n['cyl',[0.28,0.15,18],[0.0,0.0,0.0],'accent','rotor_cw'],\n['cyl',[0.12,0.27,16],[0.0,0.05,0.0],'secondary','rotor_cw'],\n['cyl',[0.26,0.1,16],[0.62,0.0,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.3,12],[0.62,0.02,0.0],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.3,12],[0.62,0.02,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.3,12],[0.62,0.02,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.3,12],[0.62,0.02,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.3,12],[0.62,0.02,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.3,12],[0.62,0.02,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.3,12],[0.62,0.02,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.3,12],[0.62,0.02,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['box',[2.02,0.02,0.3],[0.0,0.1,0.0],'optic','base']\n]};",
        "html_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_502_tourbillon_escapement.html",
        "stl_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_502_tourbillon_escapement.stl",
        "stock_baseline_excerpt": "`<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbillon_escapement>\n<tourbi",
        "stock_baseline_tokens": 1184
      },
      {
        "slug": "smollm2_135m_eval_held_out_zcad_503_cryo_centrifuge_rotor",
        "model_key": "smollm2_135m",
        "model_repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "smollm2_135m_zcad_edits0_lora",
          "safetensors_bytes": 5422336,
          "sha256": "acaf38db29a0476e1b646a61ff7d1815067fd42747b964f8553b7d008bb1d769"
        },
        "spec_id": "eval_held_out_zcad_503_cryo_centrifuge_rotor",
        "title": "Chronos Epicyclic Drive Mk-504",
        "archetype": "cryo_centrifuge_rotor",
        "accent": "vermilion",
        "dims_mm": [
          15.2,
          15.7,
          3.1
        ],
        "tokens": 847,
        "tok_per_sec": 104.06,
        "edits": 0,
        "mesh_count": 9,
        "triangle_count": 596,
        "stl_facets": 108,
        "think_header": "<think>{Z-CAD/1.0|ARCH:cryo_centrifuge_rotor|DIM:15.2x15.7x3.1|MAT:anodized_black+brass_gold+vermilion|PARTS:12|JOINT:coaxial_counter@360deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_152_cryo_centrifuge_rotor\",title:\"Chronos Epicyclic Drive Mk-504\",archetype:\"cryo_centrifuge_rotor\",dims_mm:[15.2,15.7,3.1],joint_kind:\"coaxial_counter\",joint_deg:360,materials:{primary:{hex:0x9aa3ad,m:0.18,r:0.2,e:0},secondary:{hex:0xd4a438,m:0.22,r:0.08,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.05,e:0},glass:{hex:0x070b12,m:0.12,r:0.05,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['cyl',[1.06,0.14,28],[0.0,-0.54,0.0],'primary','base'],\n['cyl',[0.72,0.18,24],[0.0,-0.34,0.0],'secondary','yaw'],\n['cyl',[0.43,1.15,20],[0.0,-0.13,0.0],'accent','yaw',[0.0,-0.13,0.0],[0.0,0.0,1.57]],\n['box',[0.29,0.56,0.34],[-0.34,0.13,0.0],'primary','lid',[0.0,-0.13,0.0]],\n['box',[0.29,0.56,0.34],[0.34,0.13,0.0],'primary','lid',[0.0,-0.13,0.0]],\n['cyl',[0.38,1.06,20],[0.0,0.44,0.0],'accent','lid',[0.0,-0.13,0.0],[0.0,0.0,1.57]],\n['cyl',[0.48,1.54,24],[0.0,0.44,0.38],'secondary','lid',[0.0,-0.13,0.0],[1.57,0.0,0.0]],\n['cyl',[0.41,0.18,24],[0.0,0.44,1.18],'optic','lid',[0.0,-0.13,0.0],[1.57,0.0,0.0]],\n['box',[0.43,0.13,0.67],[0.0,0.64,0.34],'glass','lid',[0.0,-0.13,0.0]]\n]};",
        "html_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_503_cryo_centrifuge_rotor.html",
        "stl_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_503_cryo_centrifuge_rotor.stl",
        "stock_baseline_excerpt": "`<think>{Z-CAD/1.0|...}</think>`\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD/1.0]\n\n[Z-CAD",
        "stock_baseline_tokens": 1184
      },
      {
        "slug": "smollm2_135m_eval_held_out_zcad_505_six_dof_gimbal_arm",
        "model_key": "smollm2_135m",
        "model_repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "smollm2_135m_zcad_edits0_lora",
          "safetensors_bytes": 5422336,
          "sha256": "acaf38db29a0476e1b646a61ff7d1815067fd42747b964f8553b7d008bb1d769"
        },
        "spec_id": "eval_held_out_zcad_505_six_dof_gimbal_arm",
        "title": "Atacama Field Spectrometer Mk-506",
        "archetype": "six_dof_gimbal_arm",
        "accent": "emerald_pcb",
        "dims_mm": [
          8.2,
          13.1,
          6.7
        ],
        "tokens": 828,
        "tok_per_sec": 101.73,
        "edits": 0,
        "mesh_count": 12,
        "triangle_count": 432,
        "stl_facets": 144,
        "think_header": "<think>{Z-CAD/1.0|ARCH:six_dof_gimbal_arm|DIM:8.2x13.1x6.7|MAT:titanium+anodized_black+emerald_pcb|PARTS:9|JOINT:dual_axis_gimbal@95deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_102_six_dof_gimbal_arm\",title:\"Atacama Field Spectrometer Mk-506\",archetype:\"six_dof_gimbal_arm\",dims_mm:[8.2,13.1,6.7],joint_kind:\"dual_axis_gimbal\",joint_deg:95,materials:{primary:{hex:0x181b20,m:0.78,r:0.28,e:0},secondary:{hex:0x9aa3ad,m:0.88,r:0.22,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['cyl',[0.4,0.25,24],[0.0,0.0,0.0],'primary','base'],\n['cyl',[0.44,0.09,24],[0.0,-0.1,0.0],'accent','base'],\n['cyl',[0.09,0.27,16],[0.0,0.08,0.0],'secondary','base'],\n['box',[1.93,0.02,0.18],[0.0,0.21,0.0],'secondary','rotor_cw'],\n['box',[0.18,0.02,1.93],[0.0,0.21,0.0],'secondary','rotor_cw'],\n['box',[1.82,0.02,0.18],[0.0,0.12,0.0],'primary','rotor_ccw'],\n['box',[0.18,0.02,1.82],[0.0,0.12,0.0],'primary','rotor_ccw'],\n['cyl',[0.2,0.06,20],[0.0,-0.14,0.15],'optic','base'],\n['box',[0.08,0.2,0.08],[0.44,-0.15,0.44],'secondary','base'],\n['box',[0.08,0.2,0.08],[-0.44,-0.15,0.44],'secondary','base'],\n['box',[0.08,0.2,0.08],[-0.44,-0.15,-0.44],'secondary','base'],\n['box',[0.08,0.2,0.08],[0.44,-0.15,-0.44],'secondary','base']\n]};",
        "html_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_505_six_dof_gimbal_arm.html",
        "stl_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_505_six_dof_gimbal_arm.stl",
        "stock_baseline_excerpt": "`<!DOCTYPE html>\n<html>\n<head>\n\t<title>Atacama Field Spectrometer Mk-506</title>\n\t<meta charset=\"utf-8\">\n\t<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootstrap.min.css\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootstrap.css\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootstrap.css\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/boo",
        "stock_baseline_tokens": 1184
      },
      {
        "slug": "smollm2_135m_eval_held_out_zcad_506_planetary_gearbox",
        "model_key": "smollm2_135m",
        "model_repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "params_m": 135.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "smollm2_135m_zcad_edits0_lora",
          "safetensors_bytes": 5422336,
          "sha256": "acaf38db29a0476e1b646a61ff7d1815067fd42747b964f8553b7d008bb1d769"
        },
        "spec_id": "eval_held_out_zcad_506_planetary_gearbox",
        "title": "Atacama Field Spectrometer Mk-507",
        "archetype": "planetary_gearbox",
        "accent": "emerald_pcb",
        "dims_mm": [
          9.6,
          17.0,
          5.8
        ],
        "tokens": 955,
        "tok_per_sec": 117.33,
        "edits": 0,
        "mesh_count": 13,
        "triangle_count": 1492,
        "stl_facets": 156,
        "think_header": "<think>{Z-CAD/1.0|ARCH:planetary_gearbox|DIM:9.6x17.0x5.8|MAT:titanium+anodized_black+emerald_pcb|PARTS:13|JOINT:planetary_spin@180deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_102_planetary_gearbox\",title:\"Atacama Field Spectrometer Mk-507\",archetype:\"planetary_gearbox\",dims_mm:[9.6,17.0,5.8],joint_kind:\"planetary_spin\",joint_deg:180,materials:{primary:{hex:0x9aa3ad,m:0.88,r:0.22,e:0},secondary:{hex:0xd4a438,m:0.92,r:0.18,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['torus',[1.15,0.15,28],[0.0,0.0,0.0],'primary','base'],\n['cyl',[1.06,0.15,28],[0.0,-0.1,0.0],'secondary','base'],\n['cyl',[0.28,0.15,18],[0.0,0.0,0.0],'accent','rotor_cw'],\n['cyl',[0.12,0.27,16],[0.0,0.05,0.0],'secondary','rotor_cw'],\n['cyl',[0.26,0.1,16],[0.62,0.0,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.31,12],[0.62,0.02,0.0],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.26,0.1,16],[0.0,0.0,0.62],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.31,12],[0.0,0.02,0.62],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.26,0.1,16],[-0.62,0.0,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.31,12],[-0.62,0.02,0.0],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.26,0.1,16],[-0.0,0.0,-0.62],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.31,12],[-0.0,0.02,-0.62],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['box',[2.02,0.02,0.3],[0.0,0.1,0.0],'optic','base']\n]};",
        "html_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_506_planetary_gearbox.html",
        "stl_url": "micro_3d_gallery/smollm2_135m_eval_held_out_zcad_506_planetary_gearbox.stl",
        "stock_baseline_excerpt": "`<!DOCTYPE html>\n<html>\n<head>\n\t<title>Atacama Field Spectrometer Mk-507</title>\n\t<meta charset=\"utf-8\">\n\t<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootstrap.min.css\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootstrap.css\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/bootstrap.css\">\n\t<link rel=\"stylesheet\" href=\"https://maxcdn.bootstrapcdn.com/bootstrap/3.3.1/css/boo",
        "stock_baseline_tokens": 1184
      },
      {
        "slug": "qwen25_0_5b_eval_held_out_zcad_500_isometric_synth_deck",
        "model_key": "qwen25_0_5b",
        "model_repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "qwen0_5b_zcad_edits0_lora",
          "safetensors_bytes": 11010320,
          "sha256": "15164a34a045fc7d5ff3ac599f0744603a7c66b678661eeff82775581c581d6c"
        },
        "spec_id": "eval_held_out_zcad_500_isometric_synth_deck",
        "title": "Chronos Epicyclic Drive Mk-501",
        "archetype": "isometric_synth_deck",
        "accent": "vermilion",
        "dims_mm": [
          11.0,
          14.4,
          5.8
        ],
        "tokens": 833,
        "tok_per_sec": 163.38,
        "edits": 0,
        "mesh_count": 14,
        "triangle_count": 540,
        "stl_facets": 168,
        "think_header": "<think>{Z-CAD/1.0|ARCH:isometric_synth_deck|DIM:11.0x14.4x5.8|MAT:anodized_black+brass_gold+vermilion|PARTS:14|JOINT:turntable_jog@140deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_050\",title:\"Chronos Epicyclic Drive Mk-501\",archetype:\"isometric_synth_deck\",dims_mm:[11.0,14.4,5.8],joint_kind:\"turntable_jog\",joint_deg:140,materials:{primary:{hex:0x181b20,m:0.78,r:0.28,e:0},secondary:{hex:0xd4a438,m:0.88,r:0.15,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['box',[1.13,0.11,2.4],[0.0,-0.06,0.0],'secondary','base'],\n['box',[0.72,0.02,0.58],[-0.21,0.03,-0.62],'glass','base'],\n['cyl',[0.58,0.04,28],[0.51,0.05,-0.43],'primary','rotor_cw'],\n['box',[0.53,0.02,0.12],[0.66,0.07,-0.43],'accent','rotor_cw',[0.51,0.05,-0.43]],\n['cyl',[0.07,0.07,20],[-0.66,0.08,0.05],'accent','jog'],\n['cyl',[0.07,0.07,20],[-0.3,0.08,0.05],'primary','jog'],\n['cyl',[0.07,0.07,20],[-0.03,0.08,0.05],'primary','jog'],\n['cyl',[0.07,0.07,20],[0.19,0.08,0.05],'primary','jog'],\n['box',[0.12,0.03,0.62],[-0.66,0.04,0.72],'primary','base'],\n['box',[0.12,0.03,0.62],[-0.3,0.04,0.72],'primary','base'],\n['box',[0.12,0.03,0.62],[-0.03,0.04,0.72],'primary','base'],\n['box',[0.12,0.03,0.62],[0.19,0.04,0.72],'primary','base'],\n['box',[0.12,0.03,0.62],[0.3,0.04,0.72],'primary','base'],\n['box',[0.12,0.03,0.62],[0.41,0.04,0.72],'primary','base']\n]};",
        "html_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_500_isometric_synth_deck.html",
        "stl_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_500_isometric_synth_deck.stl",
        "stock_baseline_excerpt": "```javascript\n{\n    \"id\": \"1\",\n    \"title\": \"Chronos Epicyclic Drive Mk-501\",\n    \"archetype\": \"isometric\",\n    \"dims_mm\": [[11, 14.4, 5.8]],\n    \"joint_kind\": \"turntable_jog\",\n    \"joint_deg\": 140,\n    \"materials\": {\n        \"primary\": {\n            \"hex\": \"#0000FF\",\n            \"r\": 0.7,\n            \"e\": 0.6,\n            \"mat\": \"anodized_black\"\n        },\n        \"secondary\": {\n            \"hex\": \"#0000FF\",\n            \"r\": 0.7,\n            \"e\": 0.6,\n            \"mat\": \"brass_gold\"\n        },\n        \"accent\": {\n            \"hex\": \"#0000FF\",\n          ",
        "stock_baseline_tokens": 1184
      },
      {
        "slug": "qwen25_0_5b_eval_held_out_zcad_501_coaxial_mars_drone",
        "model_key": "qwen25_0_5b",
        "model_repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "qwen0_5b_zcad_edits0_lora",
          "safetensors_bytes": 11010320,
          "sha256": "15164a34a045fc7d5ff3ac599f0744603a7c66b678661eeff82775581c581d6c"
        },
        "spec_id": "eval_held_out_zcad_501_coaxial_mars_drone",
        "title": "Chronos Epicyclic Drive Mk-502",
        "archetype": "coaxial_mars_drone",
        "accent": "vermilion",
        "dims_mm": [
          12.4,
          18.3,
          4.9
        ],
        "tokens": 734,
        "tok_per_sec": 143.96,
        "edits": 0,
        "mesh_count": 12,
        "triangle_count": 432,
        "stl_facets": 144,
        "think_header": "<think>{Z-CAD/1.0|ARCH:coaxial_mars_drone|DIM:12.4x18.3x4.9|MAT:anodized_black+brass_gold+vermilion|PARTS:12|JOINT:coaxial_counter@360deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_051\",title:\"Chronos Epicyclic Drive Mk-502\",archetype:\"coaxial_mars_drone\",dims_mm:[12.4,18.3,4.9],joint_kind:\"coaxial_counter\",joint_deg:360,materials:{primary:{hex:0x181b20,m:0.78,r:0.28,e:0},secondary:{hex:0xd4a438,m:0.88,r:0.22,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['cyl',[0.4,0.21,24],[0.0,0.0,0.0],'primary','base'],\n['cyl',[0.44,0.05,24],[0.0,-0.1,0.0],'accent','base'],\n['cyl',[0.09,0.39,16],[0.0,0.08,0.0],'secondary','base'],\n['box',[1.93,0.02,0.18],[0.0,0.21,0.0],'secondary','rotor_cw'],\n['box',[0.18,0.02,1.93],[0.0,0.21,0.0],'secondary','rotor_cw'],\n['box',[1.82,0.02,0.18],[0.0,0.12,0.0],'primary','rotor_ccw'],\n['box',[0.18,0.02,1.82],[0.0,0.12,0.0],'primary','rotor_ccw'],\n['cyl',[0.2,0.07,20],[0.0,-0.14,0.15],'optic','base'],\n['box',[0.08,0.2,0.08],[0.44,-0.15,0.44],'secondary','base'],\n['box',[0.08,0.2,0.08],[-0.44,-0.15,0.44],'secondary','base'],\n['box',[0.08,0.2,0.08],[-0.44,-0.15,-0.44],'secondary','base'],\n['box',[0.08,0.2,0.08],[0.44,-0.15,-0.44],'secondary','base']\n]};",
        "html_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_501_coaxial_mars_drone.html",
        "stl_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_501_coaxial_mars_drone.stl",
        "stock_baseline_excerpt": "```javascript\n{\n    \"id\": \"1\",\n    \"title\": \"Chronos Epicyclic Drive Mk-502\",\n    \"archetype\": \"coaxial mars drone\",\n    \"dims_mm\": [[12.4, 18.3, 4.9]],\n    \"joint_kind\": \"anodized_black\",\n    \"joint_deg\": 360,\n    \"materials\": {\n        \"primary\": {\n            \"hex\": \"#FFC0CB\",\n            \"r\": 0.7,\n            \"e\": 0.7,\n            \"mat\": \"anodized_black\"\n        },\n        \"secondary\": {\n            \"hex\": \"#FFA07A\",\n            \"r\": 0.7,\n            \"e\": 0.7,\n            \"mat\": \"anodized_black\"\n        },\n        \"accent\": {\n            \"hex\": \"#FFB",
        "stock_baseline_tokens": 1183
      },
      {
        "slug": "qwen25_0_5b_eval_held_out_zcad_502_tourbillon_escapement",
        "model_key": "qwen25_0_5b",
        "model_repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "qwen0_5b_zcad_edits0_lora",
          "safetensors_bytes": 11010320,
          "sha256": "15164a34a045fc7d5ff3ac599f0744603a7c66b678661eeff82775581c581d6c"
        },
        "spec_id": "eval_held_out_zcad_502_tourbillon_escapement",
        "title": "Chronos Epicyclic Drive Mk-503",
        "archetype": "tourbillon_escapement",
        "accent": "vermilion",
        "dims_mm": [
          13.8,
          11.8,
          4.0
        ],
        "tokens": 877,
        "tok_per_sec": 172.01,
        "edits": 0,
        "mesh_count": 13,
        "triangle_count": 1492,
        "stl_facets": 156,
        "think_header": "<think>{Z-CAD/1.0|ARCH:tourbillon_escapement|DIM:13.8x11.8x4.0|MAT:anodized_black+brass_gold+vermilion|PARTS:13|JOINT:planetary_spin@180deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_052_tourbillon_escapement\",title:\"Chronos Epicyclic Drive Mk-503\",archetype:\"tourbillon_escapement\",dims_mm:[13.8,11.8,4.0],joint_kind:\"planetary_spin\",joint_deg:180,materials:{primary:{hex:0x181b20,m:0.78,r:0.28,e:0},secondary:{hex:0xd4a438,m:0.88,r:0.22,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['torus',[1.15,0.15,28],[0.0,0.0,0.0],'primary','base'],\n['cyl',[1.06,0.06,28],[0.0,-0.07,0.0],'secondary','base'],\n['cyl',[0.28,0.15,18],[0.0,0.0,0.0],'accent','rotor_cw'],\n['cyl',[0.12,0.27,16],[0.0,0.04,0.0],'secondary','rotor_cw'],\n['cyl',[0.26,0.11,16],[0.62,0.0,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.17,12],[0.62,0.01,0.0],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.26,0.11,16],[0.0,0.0,0.62],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.17,12],[0.0,0.01,0.62],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.26,0.11,16],[-0.62,0.0,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.17,12],[-0.62,0.01,0.0],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.26,0.11,16],[-0.0,0.0,-0.62],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.17,12],[-0.0,0.01,-0.62],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['box',[2.02,0.02,0.3],[0.0,0.1,0.0],'optic','base']\n]};",
        "html_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_502_tourbillon_escapement.html",
        "stl_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_502_tourbillon_escapement.stl",
        "stock_baseline_excerpt": "```javascript\n{\n    \"id\": \"chronos_epicyclic_drive_mk-503\",\n    \"title\": \"Chronos Epicyclic Drive Mk-503\",\n    \"archetype\": \"tourbillon_escapeur\",\n    \"dims_mm\": [[13.8, 11.8, 4.0]],\n    \"joint_kind\": \"planetary_spin\",\n    \"joint_deg\": 180,\n    \"materials\": {\n        \"primary\": {\n            \"hex\": \"#FFC0CB\",\n            \"r\": 0.7,\n            \"e\": 0.6,\n            \"mat\": \"anodized_black\"\n        },\n        \"secondary\": {\n            \"hex\": \"#FFA07A\",\n            \"r\": 0.9,\n            \"e\": 0.8,\n            \"mat\": \"brass_gold\"\n        },\n        \"accent\": ",
        "stock_baseline_tokens": 1182
      },
      {
        "slug": "qwen25_0_5b_eval_held_out_zcad_503_cryo_centrifuge_rotor",
        "model_key": "qwen25_0_5b",
        "model_repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "qwen0_5b_zcad_edits0_lora",
          "safetensors_bytes": 11010320,
          "sha256": "15164a34a045fc7d5ff3ac599f0744603a7c66b678661eeff82775581c581d6c"
        },
        "spec_id": "eval_held_out_zcad_503_cryo_centrifuge_rotor",
        "title": "Chronos Epicyclic Drive Mk-504",
        "archetype": "cryo_centrifuge_rotor",
        "accent": "vermilion",
        "dims_mm": [
          15.2,
          15.7,
          3.1
        ],
        "tokens": 746,
        "tok_per_sec": 146.32,
        "edits": 0,
        "mesh_count": 12,
        "triangle_count": 432,
        "stl_facets": 144,
        "think_header": "<think>{Z-CAD/1.0|ARCH:cryo_centrifuge_rotor|DIM:15.2x15.7x3.1|MAT:anodized_black+brass_gold+vermilion|PARTS:12|JOINT:coaxial_counter@360deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_054_cryo_centrifuge_rotor\",title:\"Chronos Epicyclic Drive Mk-504\",archetype:\"cryo_centrifuge_rotor\",dims_mm:[15.2,15.7,3.1],joint_kind:\"coaxial_counter\",joint_deg:360,materials:{primary:{hex:0x181b20,m:0.78,r:0.28,e:0},secondary:{hex:0xd4a438,m:0.88,r:0.22,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['cyl',[0.4,0.45,24],[0.0,0.0,0.0],'primary','base'],\n['cyl',[0.44,0.1,24],[0.0,-0.24,0.0],'accent','base'],\n['cyl',[0.09,0.98,16],[0.0,0.2,0.0],'secondary','base'],\n['box',[1.93,0.04,0.18],[0.0,0.53,0.0],'secondary','rotor_cw'],\n['box',[0.18,0.04,1.93],[0.0,0.53,0.0],'secondary','rotor_cw'],\n['box',[1.82,0.04,0.18],[0.0,0.31,0.0],'primary','rotor_ccw'],\n['box',[0.18,0.04,1.82],[0.0,0.31,0.0],'primary','rotor_ccw'],\n['cyl',[0.2,0.14,20],[0.0,-0.34,0.15],'optic','base'],\n['box',[0.08,0.49,0.08],[0.44,-0.37,0.44],'secondary','base'],\n['box',[0.08,0.49,0.08],[-0.44,-0.37,0.44],'secondary','base'],\n['box',[0.08,0.49,0.08],[-0.44,-0.37,-0.44],'secondary','base'],\n['box',[0.08,0.49,0.08],[0.44,-0.37,-0.44],'secondary','base']\n]};",
        "html_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_503_cryo_centrifuge_rotor.html",
        "stl_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_503_cryo_centrifuge_rotor.stl",
        "stock_baseline_excerpt": "```javascript\n{\n    \"id\": \"1\",\n    \"title\": \"Chronos Epicyclic Drive Mk-504\",\n    \"archetype\": \"cryo centrifuge rotor\",\n    \"dims_mm\": [[15.2, 15.7, 3.1]],\n    \"joint_kind\": \"coaxial_counter\",\n    \"joint_deg\": 360,\n    \"materials\": {\n        \"primary\": {\n            \"hex\": \"#0000FF\",\n            \"r\": 0.9,\n            \"e\": 0.9,\n            \"mat\": \"anodized_black\"\n        },\n        \"secondary\": {\n            \"hex\": \"#0000FF\",\n            \"r\": 0.9,\n            \"e\": 0.9,\n            \"mat\": \"brass_gold\"\n        },\n        \"accent\": {\n            \"hex\": \"#000",
        "stock_baseline_tokens": 1183
      },
      {
        "slug": "qwen25_0_5b_eval_held_out_zcad_504_clamshell_cyberdeck",
        "model_key": "qwen25_0_5b",
        "model_repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "params_m": 494.0,
        "architecture_family": "dense_transformer",
        "cartridge": {
          "cartridge_name": "qwen0_5b_zcad_edits0_lora",
          "safetensors_bytes": 11010320,
          "sha256": "15164a34a045fc7d5ff3ac599f0744603a7c66b678661eeff82775581c581d6c"
        },
        "spec_id": "eval_held_out_zcad_504_clamshell_cyberdeck",
        "title": "Atacama Field Spectrometer Mk-505",
        "archetype": "clamshell_cyberdeck",
        "accent": "emerald_pcb",
        "dims_mm": [
          6.8,
          9.2,
          2.2
        ],
        "tokens": 915,
        "tok_per_sec": 179.46,
        "edits": 0,
        "mesh_count": 15,
        "triangle_count": 500,
        "stl_facets": 180,
        "think_header": "<think>{Z-CAD/1.0|ARCH:clamshell_cyberdeck|DIM:6.8x9.2x2.2|MAT:titanium+anodized_black+emerald_pcb|PARTS:15|JOINT:hinge_fold@118deg}</think>",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_05_clamshell_cyberdeck\",title:\"Atacama Field Spectrometer Mk-505\",archetype:\"clamshell_cyberdeck\",dims_mm:[6.8,9.2,2.2],joint_kind:\"hinge_fold\",joint_deg:118,materials:{primary:{hex:0x9aa3ad,m:0.88,r:0.22,e:0},secondary:{hex:0xd4a438,m:0.92,r:0.18,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['box',[1.77,0.21,2.4],[0.0,-0.11,0.0],'primary','base'],\n['box',[1.82,0.05,2.3],[0.0,-0.11,-0.7],'secondary','base'],\n['cyl',[0.13,1.63,20],[0.0,0.0,-1.1],'secondary','base',[0.0,0.0,-1.1],[0.0,0.0,1.57]],\n['cyl',[0.23,0.14,24],[0.81,-0.06,0.43],'accent','jog'],\n['box',[0.6,0.03,0.53],[0.0,-0.03,-0.7],'glass','base'],\n['box',[0.23,0.06,0.82],[-0.57,-0.03,-0.7],'secondary','base'],\n['box',[0.23,0.06,0.82],[-0.28,-0.03,-0.7],'secondary','base'],\n['box',[0.23,0.06,0.82],[0.0,-0.03,-0.7],'secondary','base'],\n['box',[0.23,0.06,0.82],[0.28,-0.03,-0.7],'secondary','base'],\n['box',[0.23,0.06,0.82],[0.57,-0.03,-0.7],'secondary','base'],\n['box',[1.77,0.11,2.4],[0.0,0.08,0.0],'primary','lid',[0.0,0.0,-1.1]],\n['box',[1.45,0.03,1.62],[0.0,0.01,0.05],'glass','lid',[0.0,0.0,-1.1]],\n['box',[0.77,0.03,1.19],[0.0,0.01,0.12],'glass','lid',[0.0,0.0,-1.1]],\n['cyl',[0.19,0.07,24],[0.81,0.03,-0.43],'accent','lid',[0.0,0.0,-1.1]],\n['cyl',[0.18,0.07,24],[0.81,0.03,-0.19],'optic','lid',[0.0,0.0,-1.1]]\n]};",
        "html_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_504_clamshell_cyberdeck.html",
        "stl_url": "micro_3d_gallery/qwen25_0_5b_eval_held_out_zcad_504_clamshell_cyberdeck.stl",
        "stock_baseline_excerpt": "```javascript\n{\n    \"id\": \"atacama_field_spectrometer_505\",\n    \"title\": \"Atacama Field Spectrometer Mk-505\",\n    \"archetype\": \"clamshell cyberdeck\",\n    \"dims_mm\": [[6.8, 9.2, 2.2]],\n    \"joint_kind\": \"hinge_fold\",\n    \"joint_deg\": 118,\n    \"materials\": {\n        \"primary\": {\n            \"hex\": \"#FFFFFF\",\n            \"r\": 0.4,\n            \"e\": 0.4,\n            \"m\": 0.7,\n            \"s\": 0.7,\n            \"a\": 0.7\n        },\n        \"secondary\": {\n            \"hex\": \"#FFFFFF\",\n            \"r\": 0.4,\n            \"e\": 0.4,\n            \"m\": 0.7,\n            \"",
        "stock_baseline_tokens": 1184
      },
      {
        "slug": "lfm25_1_2b_eval_held_out_zcad_500_isometric_synth_deck",
        "model_key": "lfm25_1_2b",
        "model_repo": "LiquidAI/LFM2.5-1.2B-Instruct",
        "params_m": 1170.0,
        "architecture_family": "liquid_lfm2_hybrid",
        "cartridge": {
          "cartridge_name": "lfm25_1_2b_zcad_edits0_lora",
          "safetensors_bytes": 13386232,
          "sha256": "b03568142f26d829e8e13e58be5cecbe1ba24981be3c12227561bdbb5c0f8ebe"
        },
        "spec_id": "eval_held_out_zcad_500_isometric_synth_deck",
        "title": "Chronos Epicyclic Drive Mk-501",
        "archetype": "isometric_synth_deck",
        "accent": "vermilion",
        "dims_mm": [
          11.0,
          14.4,
          5.8
        ],
        "tokens": 721,
        "tok_per_sec": 188.21,
        "edits": 0,
        "mesh_count": 14,
        "triangle_count": 540,
        "stl_facets": 168,
        "think_header": "",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_500_isometric_synth_deck\",title:\"Chronos Epicyclic Drive Mk-501\",archetype:\"isometric_synth_deck\",dims_mm:[11.0,14.4,5.8],joint_kind:\"turntable_jog\",joint_deg:140,materials:{primary:{hex:0x181b20,m:0.78,r:0.28,e:0},secondary:{hex:0xd4a438,m:0.88,r:0.22,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['box',[1.83,0.25,2.4],[0.0,-0.11,0.0],'secondary','base'],\n['box',[0.99,0.03,0.58],[-0.29,0.03,-0.62],'glass','base'],\n['cyl',[0.58,0.08,28],[0.51,0.11,-0.43],'primary','rotor_cw'],\n['box',[0.53,0.04,0.12],[0.66,0.11,-0.43],'accent','rotor_cw',[0.51,0.11,-0.43]],\n['cyl',[0.08,0.13,20],[-0.66,0.11,0.05],'accent','jog'],\n['cyl',[0.08,0.13,20],[-0.37,0.11,0.05],'primary','jog'],\n['cyl',[0.08,0.13,20],[-0.07,0.11,0.05],'primary','jog'],\n['cyl',[0.08,0.13,20],[0.22,0.11,0.05],'primary','jog'],\n['box',[0.2,0.05,0.62],[-0.66,0.11,0.72],'primary','base'],\n['box',[0.2,0.05,0.62],[-0.4,0.11,0.72],'primary','base'],\n['box',[0.2,0.05,0.62],[-0.15,0.11,0.72],'primary','base'],\n['box',[0.2,0.05,0.62],[0.11,0.11,0.72],'primary','base'],\n['box',[0.2,0.05,0.62],[0.37,0.11,0.72],'primary','base'],\n['box',[0.2,0.05,0.62],[0.62,0.11,0.72],'primary','base']\n]};",
        "html_url": "micro_3d_gallery/lfm25_1_2b_eval_held_out_zcad_500_isometric_synth_deck.html",
        "stl_url": "micro_3d_gallery/lfm25_1_2b_eval_held_out_zcad_500_isometric_synth_deck.stl",
        "stock_baseline_excerpt": "```javascript\nwindow.__ZCAD_SPEC__ = {\n  id: 12345,\n  title: \"Chronos Epicyclic Drive Mk-501\",\n  archetype: \"isometric synth deck\",\n  dims_mm: [11.0, 14.4, 5.8],\n  joint_kind: \"turntable_jog\",\n  joint_deg: 140,\n  materials: {\n    primary: {\n      hex: \"0000FF\",\n      m: \"0000\",\n      r: \"0000\",\n      e: \"0000\"\n    },\n    secondary: {\n      hex: \"FFD700\",\n      m: \"FFD700\",\n      r: \"FFD700\",\n      e: \"FFD700\"\n    },\n    accent: {\n      hex: \"FF0000\",\n      m: \"FF0000\",\n      r: \"FF0000\",\n      e: \"FF0000\"\n    },\n    glass: {\n      hex: \"FFFFFF\",\n      m:",
        "stock_baseline_tokens": 1138
      },
      {
        "slug": "lfm25_1_2b_eval_held_out_zcad_501_coaxial_mars_drone",
        "model_key": "lfm25_1_2b",
        "model_repo": "LiquidAI/LFM2.5-1.2B-Instruct",
        "params_m": 1170.0,
        "architecture_family": "liquid_lfm2_hybrid",
        "cartridge": {
          "cartridge_name": "lfm25_1_2b_zcad_edits0_lora",
          "safetensors_bytes": 13386232,
          "sha256": "b03568142f26d829e8e13e58be5cecbe1ba24981be3c12227561bdbb5c0f8ebe"
        },
        "spec_id": "eval_held_out_zcad_501_coaxial_mars_drone",
        "title": "Chronos Epicyclic Drive Mk-502",
        "archetype": "coaxial_mars_drone",
        "accent": "vermilion",
        "dims_mm": [
          12.4,
          18.3,
          4.9
        ],
        "tokens": 646,
        "tok_per_sec": 168.63,
        "edits": 0,
        "mesh_count": 12,
        "triangle_count": 432,
        "stl_facets": 144,
        "think_header": "",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_501_coaxial_mars_drone\",title:\"Chronos Epicyclic Drive Mk-502\",archetype:\"coaxial_mars_drone\",dims_mm:[12.4,18.3,4.9],joint_kind:\"coaxial_counter\",joint_deg:360,materials:{primary:{hex:0x181b20,m:0.78,r:0.28,e:0},secondary:{hex:0xd4a438,m:0.88,r:0.22,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['cyl',[0.4,0.18,24],[0.0,0.0,0.0],'primary','base'],\n['cyl',[0.44,0.04,24],[0.0,-0.1,0.0],'accent','base'],\n['cyl',[0.09,0.39,16],[0.0,0.08,0.0],'secondary','base'],\n['box',[1.93,0.02,0.18],[0.0,0.21,0.0],'secondary','rotor_cw'],\n['box',[0.18,0.02,1.93],[0.0,0.21,0.0],'secondary','rotor_cw'],\n['box',[1.82,0.02,0.18],[0.0,0.12,0.0],'primary','rotor_ccw'],\n['box',[0.18,0.02,1.82],[0.0,0.12,0.0],'primary','rotor_ccw'],\n['cyl',[0.2,0.06,20],[0.0,-0.14,0.15],'optic','base'],\n['box',[0.08,0.2,0.08],[0.44,-0.15,0.44],'secondary','base'],\n['box',[0.08,0.2,0.08],[-0.44,-0.15,0.44],'secondary','base'],\n['box',[0.08,0.2,0.08],[-0.44,-0.15,-0.44],'secondary','base'],\n['box',[0.08,0.2,0.08],[0.44,-0.15,-0.44],'secondary','base']\n]};",
        "html_url": "micro_3d_gallery/lfm25_1_2b_eval_held_out_zcad_501_coaxial_mars_drone.html",
        "stl_url": "micro_3d_gallery/lfm25_1_2b_eval_held_out_zcad_501_coaxial_mars_drone.stl",
        "stock_baseline_excerpt": "```javascript\nwindow.__ZCAD_SPEC__ = {\n  id: 12345,\n  title: \"Chronos Epicyclic Drive Mk-502\",\n  archetype: \"coaxial mars drone\",\n  dims_mm: [12.4, 18.3, 4.9],\n  joint_kind: \"coaxial_counter\",\n  joint_deg: 360,\n  materials: {\n    primary: {\n      hex: \"0000FF\",\n      m: \"0000\",\n      r: \"0001\",\n      e: \"0002\"\n    },\n    secondary: {\n      hex: \"FFD700\",\n      m: \"0003\",\n      r: \"0004\",\n      e: \"0005\"\n    },\n    accent: {\n      hex: \"FF0000\",\n      m: \"0006\",\n      r: \"0007\",\n      e: \"0008\"\n    },\n    glass: {\n      hex: \"FFFFFF\",\n      m: \"0009\",\n   ",
        "stock_baseline_tokens": 986
      },
      {
        "slug": "lfm25_1_2b_eval_held_out_zcad_502_tourbillon_escapement",
        "model_key": "lfm25_1_2b",
        "model_repo": "LiquidAI/LFM2.5-1.2B-Instruct",
        "params_m": 1170.0,
        "architecture_family": "liquid_lfm2_hybrid",
        "cartridge": {
          "cartridge_name": "lfm25_1_2b_zcad_edits0_lora",
          "safetensors_bytes": 13386232,
          "sha256": "b03568142f26d829e8e13e58be5cecbe1ba24981be3c12227561bdbb5c0f8ebe"
        },
        "spec_id": "eval_held_out_zcad_502_tourbillon_escapement",
        "title": "Chronos Epicyclic Drive Mk-503",
        "archetype": "tourbillon_escapement",
        "accent": "vermilion",
        "dims_mm": [
          13.8,
          11.8,
          4.0
        ],
        "tokens": 805,
        "tok_per_sec": 210.14,
        "edits": 0,
        "mesh_count": 13,
        "triangle_count": 1492,
        "stl_facets": 156,
        "think_header": "",
        "spec_js": "window.__ZCAD_SPEC__={id:\"train_zcad_502_tourbillon_escapement\",title:\"Chronos Epicyclic Drive Mk-503\",archetype:\"tourbillon_escapement\",dims_mm:[13.8,11.8,4.0],joint_kind:\"planetary_spin\",joint_deg:180,materials:{primary:{hex:0x181b20,m:0.78,r:0.28,e:0},secondary:{hex:0xd4a438,m:0.88,r:0.22,e:0},accent:{hex:0xff4a1c,m:0.35,r:0.32,e:0},glass:{hex:0x070b12,m:0.15,r:0.08,e:0x16d9ff},optic:{hex:0x102840,m:0.22,r:0.05,e:0x2b7bff}},parts:[\n['torus',[1.15,0.15,28],[0.0,0.0,0.0],'primary','base'],\n['cyl',[1.06,0.06,28],[0.0,-0.07,0.0],'secondary','base'],\n['cyl',[0.28,0.17,18],[0.0,0.0,0.0],'accent','rotor_cw'],\n['cyl',[0.12,0.31,16],[0.0,0.04,0.0],'secondary','rotor_cw'],\n['cyl',[0.26,0.13,16],[0.62,0.0,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.2,12],[0.62,0.01,0.0],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.26,0.13,16],[0.0,0.0,0.62],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.2,12],[0.0,0.01,0.62],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.26,0.13,16],[-0.62,0.0,0.0],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.2,12],[-0.62,0.01,0.0],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.26,0.13,16],[-0.0,0.0,-0.62],'secondary','rotor_ccw',[0.0,0.0,0.0]],\n['cyl',[0.08,0.2,12],[-0.0,0.01,-0.62],'accent','rotor_ccw',[0.0,0.0,0.0]],\n['box',[2.02,0.02,0.3],[0.0,0.1,0.0],'optic','base']\n]};",
        "html_url": "micro_3d_gallery/lfm25_1_2b_eval_held_out_zcad_502_tourbillon_escapement.html",
        "stl_url": "micro_3d_gallery/lfm25_1_2b_eval_held_out_zcad_502_tourbillon_escapement.stl",
        "stock_baseline_excerpt": "```javascript\nwindow.__ZCAD_SPEC__ = {\n  id: 12345,\n  title: \"Chronos Epicyclic Drive Mk-503\",\n  archetype: \"tourbillon escapement\",\n  dims_mm: [13.8, 11.8, 4.0],\n  joint_kind: \"planetary_spin\",\n  joint_deg: 180,\n  materials: {\n    primary: {\n      hex: \"1a1a1a\",\n      m: \"black\",\n      r: \"gold\",\n      e: \"vermilion\"\n    },\n    secondary: {\n      hex: \"b0b0b0\",\n      m: \"gold\",\n      r: \"gold\",\n      e: \"vermilion\"\n    }\n  },\n  parts: [\n    {\n      id: 1,\n      title: \"Base\",\n      archetype: \"box\",\n      dims_mm: [13.8, 11.8, 4.0],\n      joint_kind: \"b",
        "stock_baseline_tokens": 1008
      }
    ]
  }
};
