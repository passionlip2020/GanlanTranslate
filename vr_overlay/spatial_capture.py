"""D3D11 eye capture and projection onto a frozen OpenVR plane."""

from contextlib import suppress
import ctypes
from ctypes import POINTER, byref, c_uint, c_void_p
from dataclasses import dataclass, replace
import logging
import math

import numpy as np
import openvr
from PIL import Image, ImageDraw

from vr_overlay import d3d_texture as d3d

log = logging.getLogger(__name__)

# D3D11 mirror readback follows the validated Phase 0 implementation.
# ID3D11 interfaces inherit the IUnknown and ID3D11DeviceChild slots.
_QUERY_INTERFACE = 0
_SRV_GET_RESOURCE = 7
_SRV_GET_DESC = 8
_TEXTURE2D_GET_DESC = 10
_CONTEXT_RESOLVE_SUBRESOURCE = 57
_IID_TEXTURE2D = d3d._guid("6f15aaf2-d208-4e89-9ab4-489535d34f9c")
_MAX_STAGING_TEXTURES = 4
_ROI_MARGIN = 8
_MIN_DEPTH, _MAX_DEPTH = 0.55, 8.0


class _ShaderResourceViewDesc(ctypes.Structure):
    _fields_ = [("Format", c_uint), ("ViewDimension", c_uint), ("View", c_uint * 4)]


_FORMATS = {
    10: ("R16G16B16A16_FLOAT", 8),
    24: ("R10G10B10A2_UNORM", 4),
    28: ("R8G8B8A8_UNORM", 4),
    29: ("R8G8B8A8_UNORM_SRGB", 4),
    87: ("B8G8R8A8_UNORM", 4),
    91: ("B8G8R8A8_UNORM_SRGB", 4),
}
_TYPELESS = {
    9: ("R16G16B16A16_TYPELESS", (10,)),
    23: ("R10G10B10A2_TYPELESS", (24,)),
    27: ("R8G8B8A8_TYPELESS", (28, 29)),
    90: ("B8G8R8A8_TYPELESS", (87, 91)),
}


@dataclass(frozen=True)
class MirrorTextureInfo:
    width: int
    height: int
    dxgi_format: int
    format_name: str
    sample_count: int
    rgba_format_name: str


@dataclass(frozen=True)
class MirrorFrame:
    rgba: np.ndarray
    texture: MirrorTextureInfo
    origin: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class _MirrorEye:
    srv: c_void_p
    resource: c_void_p
    texture: c_void_p
    desc: d3d._Texture2DDesc
    pixel_format: int
    bytes_per_pixel: int
    info: MirrorTextureInfo


def get_dxgi_adapter_index(system):
    adapter_index = system.getDXGIOutputInfo()
    if adapter_index < 0:
        raise RuntimeError(
            f"OpenVR getDXGIOutputInfo() returned {adapter_index}. "
            "Check that the headset is connected and SteamVR is rendering."
        )
    return adapter_index


def decode_rgba(data, width, height, dxgi_format):
    """Convert tightly packed DXGI rows to an H x W x 4 uint8 array."""
    if dxgi_format not in _FORMATS:
        raise ValueError(f"Unsupported mirror DXGI_FORMAT {dxgi_format}")
    if dxgi_format == 10:
        channels = np.frombuffer(data, dtype="<f2").astype(np.float32).reshape(height, width, 4)
        np.nan_to_num(channels, copy=False, nan=0.0, neginf=0.0, posinf=1.0)
        return np.rint(np.clip(channels, 0, 1) * 255).astype(np.uint8)
    if dxgi_format == 24:
        packed = np.frombuffer(data, dtype="<u4").reshape(height, width)
        channels = [((packed >> shift) & 1023) for shift in (0, 10, 20)]
        rgb = [(channel * 255 + 511) // 1023 for channel in channels]
        return np.stack([*rgb, (packed >> 30) * 85], axis=-1).astype(np.uint8)
    channels = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
    if dxgi_format in (87, 91):
        return channels[:, :, [2, 1, 0, 3]].copy(order="C")
    return channels.copy()


class MirrorCapture:
    def __init__(self, system, compositor):
        self.compositor = compositor
        self.adapter_index = get_dxgi_adapter_index(system)
        self._d3d = d3d.D3D11Textures(self.adapter_index)
        self._views: dict[int, _MirrorEye] = {}
        self._staging: dict[tuple[int, int, int], c_void_p] = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._d3d is not None:
            for eye in tuple(self._views):
                self._release_eye(eye)
            for texture in self._staging.values():
                d3d._release(texture)
            self._staging.clear()
            device, self._d3d = self._d3d, None
            device.close()

    def prepare(self, eyes):
        for eye in eyes:
            if eye not in self._views:
                self._open_eye(eye)

    def texture_info(self, eye):
        view = self._views.get(eye)
        return view.info if view is not None else None

    def _open_eye(self, eye):
        if self._d3d is None:
            raise RuntimeError("MirrorCapture is closed")
        fn = self.compositor.function_table
        srv, resource, texture = c_void_p(), c_void_p(), c_void_p()
        try:
            error = fn.getMirrorTextureD3D11(eye, self._d3d.device, byref(srv))
            if error != openvr.VRCompositorError_None or not srv:
                raise RuntimeError(f"GetMirrorTextureD3D11 failed (error={error}, SRV={srv.value})")

            d3d._method(srv, _SRV_GET_RESOURCE, None, POINTER(c_void_p))(byref(resource))
            if not resource:
                raise RuntimeError("ID3D11ShaderResourceView::GetResource returned NULL")

            hr = d3d._method(resource, _QUERY_INTERFACE, d3d.HRESULT, POINTER(d3d._GUID), POINTER(c_void_p))(
                byref(_IID_TEXTURE2D), byref(texture)
            )
            d3d._check(hr, "QueryInterface(ID3D11Texture2D)")
            if not texture:
                raise RuntimeError("QueryInterface(ID3D11Texture2D) returned NULL")
            desc = d3d._Texture2DDesc()
            d3d._method(texture, _TEXTURE2D_GET_DESC, None, POINTER(d3d._Texture2DDesc))(byref(desc))
            pixel_format = self._pixel_format(srv, desc.Format)
            format_name, bytes_per_pixel = _FORMATS[pixel_format]
            texture_name = _TYPELESS[desc.Format][0] if desc.Format in _TYPELESS else format_name
            info = MirrorTextureInfo(
                desc.Width, desc.Height, desc.Format, texture_name, desc.SampleDesc.Count, format_name
            )
            view = _MirrorEye(srv, resource, texture, desc, pixel_format, bytes_per_pixel, info)
            # Keep the compositor mirror open across captures (OpenVR issue #1888).
            self._views[eye] = view
            return view
        except BaseException:
            self._release_view(srv, resource, texture)
            raise

    def _release_view(self, srv, resource, texture):
        for pointer in (texture, resource):
            if pointer:
                with suppress(Exception):
                    d3d._release(pointer)
        if srv:
            with suppress(Exception):
                self.compositor.function_table.releaseMirrorTextureD3D11(srv)

    def _release_eye(self, eye):
        view = self._views.pop(eye, None)
        if view is not None:
            self._release_view(view.srv, view.resource, view.texture)

    def capture(self, eye, region_box: tuple[int, int, int, int] | None = None) -> MirrorFrame:
        for attempt in range(2):
            view = self._views.get(eye) or self._open_eye(eye)
            box = None if region_box is None else _clamp_box(region_box, view.desc.Width, view.desc.Height)
            left, top, right, bottom = box or (0, 0, view.desc.Width, view.desc.Height)
            try:
                data = self._read_texture(view.texture, view.desc, view.pixel_format, view.bytes_per_pixel, box)
            except Exception:
                self._release_eye(eye)
                if attempt:
                    raise
            else:
                rgba = decode_rgba(data, right - left, bottom - top, view.pixel_format)
                return MirrorFrame(rgba, view.info, (left, top))

    @staticmethod
    def _pixel_format(srv, texture_format):
        if texture_format in _FORMATS:
            return texture_format
        if texture_format in _TYPELESS:
            view = _ShaderResourceViewDesc()
            d3d._method(srv, _SRV_GET_DESC, None, POINTER(_ShaderResourceViewDesc))(byref(view))
            if view.Format in _TYPELESS[texture_format][1]:
                return view.Format
            raise ValueError(f"Unsupported mirror SRV DXGI_FORMAT {view.Format} (texture {texture_format})")
        raise ValueError(f"Unsupported mirror DXGI_FORMAT {texture_format}")

    def _create_texture(self, desc):
        texture = c_void_p()
        create = d3d._method(
            self._d3d.device, d3d._DEVICE_CREATE_TEXTURE2D, d3d.HRESULT,
            POINTER(d3d._Texture2DDesc), c_void_p, POINTER(c_void_p),
        )
        try:
            d3d._check(create(byref(desc), None, byref(texture)), "CreateTexture2D")
        except Exception:
            d3d._release(texture)
            raise
        return texture

    def _staging_texture(self, width, height, pixel_format):
        key = (width, height, pixel_format)
        texture = self._staging.pop(key, None)
        if texture is None:
            texture = self._create_texture(d3d._Texture2DDesc(
                Width=width, Height=height, MipLevels=1, ArraySize=1, Format=pixel_format,
                SampleDesc=d3d._SampleDesc(1, 0), Usage=d3d.D3D11_USAGE_STAGING,
                CPUAccessFlags=d3d.D3D11_CPU_ACCESS_READ,
            ))
            if len(self._staging) >= _MAX_STAGING_TEXTURES:
                d3d._release(self._staging.pop(next(iter(self._staging))))
        self._staging[key] = texture
        return texture

    def _read_texture(self, texture, desc, pixel_format, bytes_per_pixel, box):
        context = self._d3d.context
        left, top, right, bottom = box or (0, 0, desc.Width, desc.Height)
        width, height = right - left, bottom - top
        staging = self._staging_texture(width, height, pixel_format)
        resolved = None
        try:
            if desc.SampleDesc.Count > 1:
                resolved = self._create_texture(d3d._Texture2DDesc(
                    Width=desc.Width, Height=desc.Height, MipLevels=1, ArraySize=1,
                    Format=pixel_format, SampleDesc=d3d._SampleDesc(1, 0),
                ))
                d3d._method(context, _CONTEXT_RESOLVE_SUBRESOURCE, None,
                            c_void_p, c_uint, c_void_p, c_uint, c_uint)(resolved, 0, texture, 0, pixel_format)
                texture = resolved

            if box is not None or (resolved is None and (desc.MipLevels != 1 or desc.ArraySize != 1)):
                bounds = byref(d3d._Box(left, top, 0, right, bottom, 1)) if box is not None else None
                d3d._method(context, d3d._CTX_COPY_SUBRESOURCE_REGION, None, c_void_p, c_uint, c_uint,
                            c_uint, c_uint, c_void_p, c_uint, POINTER(d3d._Box))(
                    staging, 0, 0, 0, 0, texture, 0, bounds)
            else:
                d3d._method(context, d3d._CTX_COPY_RESOURCE, None, c_void_p, c_void_p)(staging, texture)
            return self._read_staging(staging, width * bytes_per_pixel, height)
        except Exception:
            d3d._release(self._staging.pop((width, height, pixel_format)))
            raise
        finally:
            if resolved is not None:
                d3d._release(resolved)

    def _read_staging(self, staging, row_size, height):
        context = self._d3d.context
        mapped = d3d._MappedSubresource()
        map_texture = d3d._method(
            context, d3d._CTX_MAP, d3d.HRESULT, c_void_p, c_uint, c_uint, c_uint,
            POINTER(d3d._MappedSubresource),
        )
        d3d._check(map_texture(staging, 0, d3d.D3D11_MAP_READ, 0, byref(mapped)), "Map")
        try:
            if not mapped.pData or mapped.RowPitch < row_size:
                raise RuntimeError(f"Map returned invalid data or row pitch ({mapped.RowPitch})")
            return b"".join(
                ctypes.string_at(mapped.pData + row * mapped.RowPitch, row_size)
                for row in range(height)
            )
        finally:
            d3d._method(context, d3d._CTX_UNMAP, None, c_void_p, c_uint)(staging, 0)


def _clamp_box(box, width, height):
    left, top, right, bottom = (max(0, min(limit, value))
                                for limit, value in zip((width, height, width, height), box))
    if right > left and bottom > top:
        return left, top, right, bottom


def matrix34_to_44(matrix):
    result = np.eye(4)
    result[:3, :] = getattr(matrix, "m", matrix)
    return result


def to_hmd34(matrix):
    result = openvr.HmdMatrix34_t()
    for row, values in zip(result.m, matrix[:3]):
        row[:] = values
    return result


def clip_polygon(points, axis, limit, sign):
    """Clip a convex polygon against one axis-aligned half-space."""
    if len(points) == 0:
        return []
    clipped = []
    start = points[-1]
    for end in points:
        start_side = sign * (start[axis] - limit)
        end_side = sign * (end[axis] - limit)
        if (start_side >= 0) != (end_side >= 0):
            clipped.append(start + (end - start) * (start_side / (start_side - end_side)))
        if end_side >= 0:
            clipped.append(end)
        start = end
    return clipped


def polygon_area(points):
    x, y = np.asarray(points).T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


@dataclass(frozen=True)
class CapturePlane:
    transform: np.ndarray
    width: float
    height: float

    def local_to_world(self, uv):
        u, v = np.asarray(uv).T
        local = np.stack(((u - 0.5) * self.width, (0.5 - v) * self.height,
                          np.zeros_like(u), np.ones_like(u)), axis=-1)
        return (local @ self.transform.T)[..., :3]

    def intersect(self, origin, direction):
        """Return UV at the intersection of one or more world-space rays."""
        inverse = np.linalg.inv(self.transform)
        local_origin = inverse[:3, :3] @ origin + inverse[:3, 3]
        local_dir = np.asarray(direction) @ inverse[:3, :3].T
        z = local_dir[..., 2]
        if np.any(np.abs(z) < 1e-9):
            raise ValueError("Ray is parallel to the capture plane")
        distance = -local_origin[2] / z
        if np.any(distance <= 0):
            raise ValueError("Capture plane is behind the ray")
        point = local_origin + local_dir * np.expand_dims(distance, -1)
        return np.stack((0.5 + point[..., 0] / self.width, 0.5 - point[..., 1] / self.height), axis=-1)


def ray_hit(plane, hand, *, front_only=False, pitch_deg=0.0):
    if plane is None or hand.pose is None:
        return None
    theta = math.radians(pitch_deg)
    origin = hand.pose[:3, 3]
    direction = hand.pose[:3, :3] @ (0.0, math.sin(theta), -math.cos(theta))
    if front_only and np.dot(direction, plane.transform[:3, 2]) >= -1e-9:
        return None
    try:
        uv = plane.intersect(origin, direction)
    except ValueError:
        return None
    if np.all((0 <= uv) & (uv <= 1)):
        return float(np.linalg.norm(plane.local_to_world(uv) - origin)), uv
    return None


@dataclass(frozen=True)
class EyeProjection:
    world_from_eye: np.ndarray
    projection: np.ndarray
    width: int
    height: int

    def _to_eye(self, world):
        points = np.asarray(world)
        eye_from_world = np.linalg.inv(self.world_from_eye)
        return points @ eye_from_world[:3, :3].T + eye_from_world[:3, 3]

    def _project_eye(self, eye):
        eye = np.asarray(eye)
        clip = eye @ self.projection[:, :3].T + self.projection[:, 3]
        if not np.isfinite(clip).all() or np.any(clip[..., 3] <= 0):
            raise ValueError("Invalid eye projection")
        ndc = clip[..., :2] / clip[..., 3:4]
        return (ndc * (1, -1) + 1) * (self.width / 2, self.height / 2)

    def project(self, world):
        eye = self._to_eye(world)
        if np.any(eye[..., 2] >= 0):
            raise ValueError("Point is behind the eye")
        return self._project_eye(eye)

    def visible_polygon(self, plane):
        corners = plane.local_to_world(((0, 0), (1, 0), (1, 1), (0, 1)))
        eye = clip_polygon(self._to_eye(corners), 2, -0.05, -1)
        if len(eye) < 3:
            return []
        pixels = self._project_eye(eye)
        for axis, limit, sign in ((0, 0, 1), (0, self.width, -1),
                                  (1, 0, 1), (1, self.height, -1)):
            pixels = clip_polygon(pixels, axis, limit, sign)
        return pixels

    def _eye_rays(self, pixels):
        """Return eye-space rays parameterized by positive axial depth."""
        ndc = (np.asarray(pixels, dtype=float) / (self.width, self.height) * 2 - 1) * (1, -1)
        clip = np.concatenate((ndc, np.ones_like(ndc)), axis=-1)
        eye = clip @ np.linalg.inv(self.projection).T
        return eye[..., :3] / -eye[..., 2:3]

    def unproject(self, pixels, plane):
        """Cast eye rays through edge-based mirror-image pixel coordinates."""
        direction = self._eye_rays(pixels) @ self.world_from_eye[:3, :3].T
        return plane.intersect(self.world_from_eye[:3, 3], direction)


@dataclass(frozen=True)
class StereoPair:
    image: Image.Image | np.ndarray
    projection: EyeProjection
    origin: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class CapturedRegion:
    image: Image.Image
    origin: tuple[int, int]
    projection: EyeProjection
    stereo: StereoPair | None = None

    def quad_on_plane(self, quad, plane):
        return self.projection.unproject(np.asarray(quad) + self.origin, plane)


def _plane_bounds(projection, plane):
    polygon = projection.visible_polygon(plane)
    if len(polygon) < 3:
        raise ValueError("Viewfinder is outside the mirror image")
    if polygon_area(polygon) < 1:
        raise ValueError("Viewfinder covers too few pixels")
    return polygon, _pixel_bounds(polygon, projection.width, projection.height)


def _pixel_bounds(points, width, height, margin=0):
    x, y = np.asarray(points).reshape(-1, 2).T
    return _clamp_box((math.floor(x.min()) - margin, math.floor(y.min()) - margin,
                       math.ceil(x.max()) + margin, math.ceil(y.max()) + margin), width, height)


def crop_region(image, projection, plane, origin=(0, 0)):
    polygon, (left, top, right, bottom) = _plane_bounds(projection, plane)
    x, y = origin
    local_box = (left - x, top - y, right - x, bottom - y)
    if local_box[0] < 0 or local_box[1] < 0 or local_box[2] > image.width or local_box[3] > image.height:
        raise ValueError("Mirror ROI does not cover the viewfinder")
    cropped = image.crop(local_box).convert("RGB")
    if min(cropped.size) < 2:
        raise ValueError("Viewfinder covers too few pixels")
    # A head movement during the hide interval can skew the projected quadrilateral.
    # Fill pixels outside it so OCR only reads text inside the viewfinder.
    mask = Image.new("L", cropped.size)
    offset = (left, top)
    ImageDraw.Draw(mask).polygon([tuple(p - offset) for p in polygon], fill=255)
    return CapturedRegion(Image.composite(cropped, Image.new("RGB", cropped.size, "white"), mask),
                          offset, projection)


def _sample_luma(image, pixels):
    """Bilinearly sample grayscale or RGB at edge-based mirror pixel coordinates."""
    x, y = np.moveaxis(pixels - 0.5, -1, 0)
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    dx, dy = x - x0, y - y0

    def luma(rows, cols):
        values = image[rows, cols]
        if image.ndim == 2:
            return values
        return values[..., 0] * 0.299 + values[..., 1] * 0.587 + values[..., 2] * 0.114

    top = (1 - dx) * luma(y0, x0) + dx * luma(y0, x1)
    bottom = (1 - dx) * luma(y1, x0) + dx * luma(y1, x1)
    return (1 - dy) * top + dy * bottom


def _match_depth(center, extent, main, other, origin, projection, other_clip, other_scale, inverse_depths,
                 other_origin=(0, 0)):
    # Subsample at most 36 pixels in each direction. Project the whole patch
    # through both cameras so different eye FOVs and cant angles are supported.
    axis = np.linspace(-0.5, 0.5, 12)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    pixels = center + offsets * extent
    if np.any(pixels < 0.5) or np.any(pixels > np.array(main.shape[1::-1]) - 0.5):
        return None
    template = _sample_luma(main, pixels)
    template -= template.mean()
    template_norm = np.sqrt(np.sum(template ** 2))
    if template_norm < 4 * np.sqrt(template.size):
        return None

    rays = projection._eye_rays(np.vstack((center, pixels)) + origin)
    # Dividing homogeneous clip coordinates by depth leaves the same pixels.
    clip = rays @ other_clip[:, :3].T + inverse_depths[:, None, None] * other_clip[:, 3]
    w = clip[..., 3]
    projected = (clip[..., :2] / np.where(w > 0, w, 1)[..., None] * (1, -1) + 1) * other_scale
    projected -= other_origin
    valid = ((w > 0).all(axis=1) & (projected >= 0.5).all(axis=(1, 2))
             & (projected <= np.array(other.shape[1::-1]) - 0.5).all(axis=(1, 2)))
    if not valid.any():
        return None
    patches = _sample_luma(other, projected[valid, 1:])
    patches -= patches.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.sum(patches ** 2, axis=1))
    scores = np.full(len(inverse_depths), -np.inf)
    scores[valid] = np.divide(np.sum(patches * template, axis=1), norms * template_norm,
                              out=np.full(len(norms), -np.inf), where=norms >= 4 * np.sqrt(template.size))
    peak = int(scores.argmax())
    score = scores[peak]
    if score < 0.65:
        return None
    # Adjacent samples of the same peak are correlated, especially at small disparities.
    shift = projected[:, 0] - projected[peak, 0]
    remote = (np.abs(np.arange(len(scores)) - peak) > 2) & (np.sum(shift ** 2, axis=1) > 4 ** 2)
    remote &= np.isfinite(scores)
    if not remote.any() or score - scores[remote].max() < 0.08:
        return None

    inverse_depth = inverse_depths[peak]
    if 0 < peak < len(scores) - 1:
        left, middle, right = scores[peak - 1:peak + 2]
        if np.isfinite(left) and np.isfinite(right) and left + right < 2 * middle:
            offset = 0.5 * (left - right) / (left + right - 2 * middle)
            inverse_depth += offset * (inverse_depths[1] - inverse_depths[0])
    return 1 / inverse_depth, score


def _stereo_roi(region, other):
    left, top = region.origin
    right, bottom = left + region.image.width, top + region.image.height
    main = region.projection
    rays = main._eye_rays(((left, top), (left, bottom), (right, top), (right, bottom)))
    other_from_main = np.linalg.inv(other.world_from_eye) @ main.world_from_eye
    # Homogeneous coordinates are affine in the main pixels and inverse depth.
    # With positive w, rectangle corners at both limits bound all stereo samples.
    clip = other.projection @ other_from_main
    inverse_depth = np.array((1 / _MIN_DEPTH, 1 / _MAX_DEPTH))[:, None, None]
    bounds = rays @ clip[:, :3].T + inverse_depth * clip[:, 3]
    if not np.isfinite(bounds).all() or np.any(bounds[..., 3] <= 0):
        return None
    pixels = (bounds[..., :2] / bounds[..., 3:4] * (1, -1) + 1) * (other.width / 2, other.height / 2)
    return _pixel_bounds(pixels, other.width, other.height, _ROI_MARGIN)


def estimate_depth_plane(region, plane, boxes, *, min_depth=_MIN_DEPTH, max_depth=_MAX_DEPTH) -> CapturePlane:
    """Match OCR patches along stereo epipolar lines and rescale about the main eye."""
    stereo = region.stereo
    if stereo is None or len(boxes) == 0:
        return plane

    main, other = np.asarray(region.image), np.asarray(stereo.image)
    projection = region.projection
    other_projection = stereo.projection
    other_clip = (other_projection.projection @ np.linalg.inv(other_projection.world_from_eye)
                  @ projection.world_from_eye)
    other_scale = np.array((other_projection.width, other_projection.height)) / 2
    inverse_depths = np.linspace(1 / max_depth, 1 / min_depth, 56)
    ranked = sorted(((polygon_area(box.quad), index) for index, box in enumerate(boxes)), reverse=True)
    estimates = []
    for area, index in ranked[:12]:
        quad = np.asarray(boxes[index].quad)
        extent = np.minimum(36, np.ptp(quad, axis=0) - 1)
        if area <= 0 or min(extent) < 5:
            continue
        match = _match_depth(quad.mean(axis=0), extent, main, other, region.origin, projection,
                             other_clip, other_scale, inverse_depths, stereo.origin)
        if match is not None:
            depth, score = match
            estimates.append((depth, score * np.sqrt(area)))

    if not estimates:
        return plane
    depths, weights = np.asarray(sorted(estimates)).T
    z_est = depths[np.searchsorted(np.cumsum(weights), weights.sum() / 2)]
    center = plane.transform[:3, 3]
    z_old = -projection._to_eye(center)[2]
    if not np.isfinite(z_old) or z_old <= 0:
        return plane
    origin = projection.world_from_eye[:3, 3]
    scale = z_est / z_old
    transform = plane.transform.copy()
    transform[:3, 3] = origin + (center - origin) * scale
    return CapturePlane(transform, plane.width * scale, plane.height * scale)


class SpatialCapture:
    def __init__(self, system, compositor, eye=openvr.Eye_Left, stereo=True):
        self.system = system
        self.compositor = compositor
        self.eye = eye
        self.stereo = stereo
        self.poses = (openvr.TrackedDevicePose_t * 1)()
        self._mirror = None

    def frame_index(self):
        # The HMD vsync counter also advances on reprojected compositor frames.
        valid, _, index = self.system.getTimeSinceLastVsync()
        return index if valid else None

    def prepare(self):
        if self._mirror is None:
            self._mirror = MirrorCapture(self.system, self.compositor)
        self._mirror.prepare((self.eye,))
        if self.stereo:
            other = openvr.Eye_Right if self.eye == openvr.Eye_Left else openvr.Eye_Left
            try:
                self._mirror.prepare((other,))
            except Exception:
                log.debug("Could not prepare the secondary eye")

    def capture(self, plane):
        if self._mirror is None:
            self._mirror = MirrorCapture(self.system, self.compositor)
        self.system.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseStanding, 0.0, self.poses)
        pose = self.poses[openvr.k_unTrackedDeviceIndex_Hmd]
        if not (pose.bPoseIsValid and pose.bDeviceIsConnected):
            raise RuntimeError("Headset tracking unavailable at capture")
        world_from_head = matrix34_to_44(pose.mDeviceToAbsoluteTracking)
        def primary_roi(projection):
            polygon, _ = _plane_bounds(projection, plane)
            return _pixel_bounds(polygon, projection.width, projection.height, _ROI_MARGIN)

        image, projection, origin = self._capture_eye(self.eye, world_from_head, primary_roi)
        region = crop_region(image, projection, plane, origin)
        if self.stereo:
            other = openvr.Eye_Right if self.eye == openvr.Eye_Left else openvr.Eye_Left
            try:
                other_image, other_projection, other_origin = self._capture_eye(
                    other, world_from_head, lambda projection: _stereo_roi(region, projection),
                )
                region = replace(region, stereo=StereoPair(other_image.convert("L"), other_projection, other_origin))
            except Exception:
                log.debug("Could not capture the secondary eye")
        return region

    def _capture_eye(self, eye, world_from_head, roi):
        world_from_eye = world_from_head @ matrix34_to_44(self.system.getEyeToHeadTransform(eye))
        matrix = np.array(self.system.getProjectionMatrix(eye, 0.05, 100.0).m)
        info = self._mirror.texture_info(eye)
        box = roi(EyeProjection(world_from_eye, matrix, info.width, info.height)) if info is not None else None
        frame = self._mirror.capture(eye, region_box=box) if box is not None else self._mirror.capture(eye)
        if box is not None and (info.width, info.height) != (frame.texture.width, frame.texture.height):
            # Readback can reopen the mirror with a different render resolution.
            frame = self._mirror.capture(eye)
        return (Image.fromarray(frame.rgba),
                EyeProjection(world_from_eye, matrix, frame.texture.width, frame.texture.height), frame.origin)

    def close(self):
        if self._mirror is not None:
            self._mirror.close()
            self._mirror = None
