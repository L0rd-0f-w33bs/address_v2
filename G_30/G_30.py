# -*- coding: utf-8 -*-
"""G_30_opt: G_30 plus current-2025 ward->province recovery and bounded small-list street fuzzy."""

import re
import time
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import combinations

class Solution:
    """Address parser whose output vocabulary comes from the grader's 3 lists.

    The indices are rebuilt from the supplied lists.  A compact current-2025
    ward -> province table is embedded only to recover a missing province
    after a ward was matched; no old street database is read.  Standard
    library only.  Small street lists use bigram/bit-parallel matching with a
    bounded per-address street-fuzzy budget; larger street lists already do.
    """

    # ------------------------------------------------------------ constants
    _Y_TO_I = dict(zip("yỳýỷỹỵ", "iìíỉĩị"))
    _I_TO_Y = dict(zip("iìíỉĩị", "yỳýỷỹỵ"))
    _CONSONANTS = set("bcdđghklmnpqrstvx")
    _TONE_FIX = None

    _ROLES = ("street", "ward", "province")
    _STRIP_PROVINCE = ("Thành phố", "Tỉnh", "TP.", "TP", "Tp.", "Tp", "T.", "T")
    _STRIP_WARD = ("Phường", "Xã", "Thị trấn", "Đặc khu", "P.", "P", "X.", "X",
                   "TT.", "TT", "F.", "F")
    # No "Số" here: a list entry "Số 63 Nguyễn Chí Thanh" must not become
    # "63 Nguyễn Chí Thanh" (that would swallow a generated house number 63).
    _STRIP_STREET = ("Đường", "Phố", "Ngõ", "Hẻm", "Ngách", "Kiệt")

    _CITY_SHORTS = {
        "Hà Nội", "Quảng Ninh", "Bắc Ninh", "Hải Phòng", "Huế",
        "Đà Nẵng", "Đồng Nai", "Hồ Chí Minh", "Cần Thơ",
    }
    _PROVINCE_SHORTS = {
        "Hà Nội", "Cao Bằng", "Tuyên Quang", "Điện Biên", "Lai Châu", "Sơn La",
        "Lào Cai", "Thái Nguyên", "Lạng Sơn", "Quảng Ninh", "Bắc Ninh", "Phú Thọ",
        "Hải Phòng", "Hưng Yên", "Ninh Bình", "Thanh Hóa", "Nghệ An", "Hà Tĩnh",
        "Quảng Trị", "Huế", "Đà Nẵng", "Quảng Ngãi", "Gia Lai", "Khánh Hòa",
        "Đắk Lắk", "Lâm Đồng", "Đồng Nai", "Hồ Chí Minh", "Tây Ninh", "Đồng Tháp",
        "Vĩnh Long", "An Giang", "Cần Thơ", "Cà Mau",
    }

    # Single tokens that may be type/area/house prefixes.  They are only
    # stripped as a *leading* part; the full candidate is always scored too,
    # so a real name starting with one of these words is not lost.
    _REMOVABLE_TOKENS = {
        "thành", "phố", "tỉnh", "tp", "t",
        "phường", "xã", "thị", "trấn", "đặc", "khu", "p", "x", "f", "tt",
        "đường", "ngõ", "hẻm", "ngách", "kiệt", "đ", "ng", "h", "k",
        "số", "nhà", "lô", "tổ", "thôn", "ấp", "xóm", "bản",
        "khu phố", "kp", "tdp", "cụm", "quận", "huyện",
    }
    _CHAR_PREFIXES = tuple(sorted(_REMOVABLE_TOKENS | {
        "thànhphố", "thịtrấn", "đặckhu", "khuphố", "sốnhà", "thịxã",
    }, key=len, reverse=True))
    _SHORT_PREFIXES = {"p", "x", "f", "t", "tp", "tt", "đ", "h", "k", "ng"}
    _CHAR_PREFIXES_BY_CH = {}
    for _p in _CHAR_PREFIXES:
        _pc = _p.casefold()
        _CHAR_PREFIXES_BY_CH.setdefault(_pc[0], []).append(
            (_pc, len(_p), _pc in _SHORT_PREFIXES)
        )
    _CHAR_PREFIXES_BY_CH = {k: tuple(v) for k, v in _CHAR_PREFIXES_BY_CH.items()}
    _REPAIR_SKIP_FIRST = frozenset({
        "đường", "phố", "ngõ", "hẻm", "ngách", "kiệt",
        "đ", "ng", "h", "k", "số",
    })
    _ROLE_ORDER = {"province": 0, "ward": 1, "street": 2}
    _VN_ASCII_TABLE = str.maketrans(
        "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ",
        "aaaaaaaaaaaaaaaaadeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyy",
    )
    _WARD_TO_PROVINCE_CACHE = None
    _RE_SPLIT = re.compile(r"[,;]")
    _RE_ALNUM = re.compile(r"[^\W\d_]+|\d+")
    _RE_TRAILING_PHONE = re.compile(
        r"(?:\s*[-–—,;:]\s*)?"
        r"(?:\b(?:điện thoại|đt|dt|sđt|sdt|dđ|dd|hotline|"
        r"liên hệ|lh|phone|tel|mobile)\b\s*[:.\-]?\s*)?"
        r"\b0\d{8,10}\b\s*$",
        re.I,
    )
    _RE_TRAILING_COUNTRY = re.compile(
        r"(?:\s*[,;]\s*)?"
        r"(?:\bViệt Nam\b|\bVN\b|gần chợ|\b\d{5,6}\b)\s*$",
        re.I,
    )
    _RE_LEADING_LABEL = re.compile(
        r"^\s*(?:địa\s*chỉ|đ/c|address)\s*[:.\-–—]?\s*",
        re.I,
    )
    _RE_LEADING_PHONE = re.compile(
        r"^\s*[^,;]{0,60}?\b0\d{8,10}\b\s*(?:[-–—:]\s*)?(?:[,;]\s*)?"
        r"(?=\s*[^\s,;.])"
    )
    # Bounded number of street fuzzy searches per address.  Small street
    # lists use bigram/bit-parallel search; the budget keeps comma-less
    # malformed rows inside the 0.01 s average target.
    _STREET_FUZZY_BUDGET = 5
    # Per-address time budget (seconds), checked cooperatively.  The grader
    # gives the whole group zero if a single address takes >= 0.1 s; 0.04 s
    # leaves headroom for the final result construction and OS jitter.
    _TIME_BUDGET = 0.04
    _ADMIN_WARDS = """
Hà Nội	Phường Ba Đình|Phường Ngọc Hà|Phường Giảng Võ|Phường Hoàn Kiếm|Phường Cửa Nam|Phường Phú Thượng|Phường Hồng Hà|Phường Tây Hồ|Phường Bồ Đề|Phường Việt Hưng|Phường Phúc Lợi|Phường Long Biên|Phường Nghĩa Đô|Phường Cầu Giấy|Phường Yên Hòa|Phường Ô Chợ Dừa|Phường Láng|Phường Văn Miếu - Quốc Tử Giám|Phường Kim Liên|Phường Đống Đa|Phường Hai Bà Trưng|Phường Vĩnh Tuy|Phường Bạch Mai|Phường Vĩnh Hưng|Phường Định Công|Phường Tương Mai|Phường Lĩnh Nam|Phường Hoàng Mai|Phường Hoàng Liệt|Phường Yên Sở|Phường Phương Liệt|Phường Khương Đình|Phường Thanh Xuân|Xã Sóc Sơn|Xã Kim Anh|Xã Trung Giã|Xã Đa Phúc|Xã Nội Bài|Xã Đông Anh|Xã Phúc Thịnh|Xã Thư Lâm|Xã Thiên Lộc|Xã Vĩnh Thanh|Xã Phù Đổng|Xã Thuận An|Xã Gia Lâm|Xã Bát Tràng|Phường Từ Liêm|Phường Thượng Cát|Phường Đông Ngạc|Phường Xuân Đỉnh|Phường Tây Tựu|Phường Phú Diễn|Phường Xuân Phương|Phường Tây Mỗ|Phường Đại Mỗ|Xã Thanh Trì|Phường Thanh Liệt|Xã Đại Thanh|Xã Ngọc Hồi|Xã Nam Phù|Xã Yên Xuân|Xã Quang Minh|Xã Yên Lãng|Xã Tiến Thắng|Xã Mê Linh|Phường Kiến Hưng|Phường Hà Đông|Phường Yên Nghĩa|Phường Phú Lương|Phường Sơn Tây|Phường Tùng Thiện|Xã Đoài Phương|Xã Quảng Oai|Xã Cổ Đô|Xã Minh Châu|Xã Vật Lại|Xã Bất Bạt|Xã Suối Hai|Xã Ba Vì|Xã Yên Bài|Xã Phúc Thọ|Xã Phúc Lộc|Xã Hát Môn|Xã Đan Phượng|Xã Liên Minh|Xã Ô Diên|Xã Hoài Đức|Xã Dương Hòa|Xã Sơn Đồng|Xã An Khánh|Phường Dương Nội|Xã Quốc Oai|Xã Kiều Phú|Xã Hưng Đạo|Xã Phú Cát|Xã Thạch Thất|Xã Hạ Bằng|Xã Hòa Lạc|Xã Tây Phương|Phường Chương Mỹ|Xã Phú Nghĩa|Xã Xuân Mai|Xã Quảng Bị|Xã Trần Phú|Xã Hòa Phú|Xã Thanh Oai|Xã Bình Minh|Xã Tam Hưng|Xã Dân Hòa|Xã Thường Tín|Xã Hồng Vân|Xã Thượng Phúc|Xã Chương Dương|Xã Phú Xuyên|Xã Phượng Dực|Xã Chuyên Mỹ|Xã Đại Xuyên|Xã Vân Đình|Xã Ứng Thiên|Xã Ứng Hòa|Xã Hòa Xá|Xã Mỹ Đức|Xã Phúc Sơn|Xã Hồng Sơn|Xã Hương Sơn
Cao Bằng	Phường Thục Phán|Phường Nùng Trí Cao|Phường Tân Giang|Xã Bảo Lâm|Xã Lý Bôn|Xã Nam Quang|Xã Quảng Lâm|Xã Yên Thổ|Xã Bảo Lạc|Xã Cốc Pàng|Xã Cô Ba|Xã Khánh Xuân|Xã Xuân Trường|Xã Hưng Đạo|Xã Huy Giáp|Xã Sơn Lộ|Xã Thông Nông|Xã Cần Yên|Xã Thanh Long|Xã Trường Hà|Xã Lũng Nặm|Xã Tổng Cọt|Xã Hà Quảng|Xã Trà Lĩnh|Xã Quang Hán|Xã Quang Trung|Xã Trùng Khánh|Xã Đình Phong|Xã Đàm Thủy|Xã Đoài Dương|Xã Lý Quốc|Xã Quang Long|Xã Hạ Lang|Xã Vinh Quý|Xã Quảng Uyên|Xã Độc Lập|Xã Hạnh Phúc|Xã Bế Văn Đàn|Xã Phục Hòa|Xã Hòa An|Xã Nam Tuấn|Xã Nguyễn Huệ|Xã Bạch Đằng|Xã Nguyên Bình|Xã Tĩnh Túc|Xã Ca Thành|Xã Minh Tâm|Xã Phan Thanh|Xã Tam Kim|Xã Thành Công|Xã Đông Khê|Xã Canh Tân|Xã Kim Đồng|Xã Minh Khai|Xã Thạch An|Xã Đức Long
Tuyên Quang	Phường Hà Giang 2|Phường Hà Giang 1|Xã Ngọc Đường|Xã Phú Linh|Xã Lũng Cú|Xã Đồng Văn|Xã Sà Phìn|Xã Phố Bảng|Xã Lũng Phìn|Xã Mèo Vạc|Xã Sơn Vĩ|Xã Sủng Máng|Xã Khâu Vai|Xã Tát Ngà|Xã Niêm Sơn|Xã Yên Minh|Xã Thắng Mố|Xã Bạch Đích|Xã Mậu Duệ|Xã Ngọc Long|Xã Đường Thượng|Xã Du Già|Xã Quản Bạ|Xã Cán Tỷ|Xã Nghĩa Thuận|Xã Tùng Vài|Xã Lùng Tám|Xã Vị Xuyên|Xã Minh Tân|Xã Thuận Hoà|Xã Tùng Bá|Xã Thanh Thủy|Xã Lao Chải|Xã Cao Bồ|Xã Thượng Sơn|Xã Việt Lâm|Xã Linh Hồ|Xã Bạch Ngọc|Xã Minh Sơn|Xã Giáp Trung|Xã Bắc Mê|Xã Minh Ngọc|Xã Yên Cường|Xã Đường Hồng|Xã Hoàng Su Phì|Xã Bản Máy|Xã Thàng Tín|Xã Tân Tiến|Xã Pờ Ly Ngài|Xã Nậm Dịch|Xã Hồ Thầu|Xã Thông Nguyên|Xã Pà Vầy Sủ|Xã Xín Mần|Xã Trung Thịnh|Xã Nấm Dẩn|Xã Quảng Nguyên|Xã Khuôn Lùng|Xã Bắc Quang|Xã Vĩnh Tuy|Xã Đồng Tâm|Xã Tân Quang|Xã Bằng Hành|Xã Liên Hiệp|Xã Hùng An|Xã Đồng Yên|Xã Tiên Nguyên|Xã Yên Thành|Xã Quang Bình|Xã Tân Trịnh|Xã Bằng Lang|Xã Xuân Giang|Xã Tiên Yên|Phường Nông Tiến|Phường Minh Xuân|Xã Nà Hang|Xã Thượng Nông|Xã Côn Lôn|Xã Yên Hoa|Xã Hồng Thái|Xã Lâm Bình|Xã Thượng Lâm|Xã Chiêm Hoá|Xã Bình An|Xã Minh Quang|Xã Trung Hà|Xã Tân Mỹ|Xã Yên Lập|Xã Tân An|Xã Kiên Đài|Xã Kim Bình|Xã Hoà An|Xã Tri Phú|Xã Yên Nguyên|Xã Hàm Yên|Xã Bạch Xa|Xã Phù Lưu|Xã Yên Phú|Xã Bình Xa|Xã Thái Sơn|Xã Thái Hoà|Xã Hùng Đức|Xã Lực Hành|Xã Kiến Thiết|Xã Xuân Vân|Xã Hùng Lợi|Xã Trung Sơn|Xã Tân Long|Xã Yên Sơn|Xã Thái Bình|Phường Mỹ Lâm|Phường An Tường|Phường Bình Thuận|Xã Nhữ Khê|Xã Sơn Dương|Xã Tân Trào|Xã Bình Ca|Xã Minh Thanh|Xã Đông Thọ|Xã Tân Thanh|Xã Hồng Sơn|Xã Phú Lương|Xã Sơn Thuỷ|Xã Trường Sinh
Điện Biên	Phường Điện Biên Phủ|Phường Mường Lay|Xã Sín Thầu|Xã Mường Nhé|Xã Nậm Kè|Xã Mường Toong|Xã Quảng Lâm|Xã Mường Chà|Xã Nà Hỳ|Xã Na Sang|Xã Chà Tở|Xã Nà Bủng|Xã Mường Tùng|Xã Pa Ham|Xã Nậm Nèn|Xã Si Pa Phìn|Xã Mường Pồn|Xã Na Son|Xã Xa Dung|Xã Mường Luân|Xã Tủa Chùa|Xã Tủa Thàng|Xã Sín Chải|Xã Sính Phình|Xã Sáng Nhè|Xã Tuần Giáo|Xã Mường Ảng|Xã Pú Nhung|Xã Mường Mùn|Xã Chiềng Sinh|Xã Quài Tở|Xã Búng Lao|Xã Mường Lạn|Xã Nà Tấu|Xã Mường Phăng|Xã Thanh Nưa|Phường Mường Thanh|Xã Thanh Yên|Xã Thanh An|Xã Sam Mứn|Xã Núa Ngam|Xã Mường Nhà|Xã Pu Nhi|Xã Phình Giàng|Xã Tìa Dình
Lai Châu	Phường Đoàn Kết|Xã Bình Lư|Xã Sin Suối Hồ|Xã Tả Lèng|Phường Tân Phong|Xã Bản Bo|Xã Khun Há|Xã Bum Tở|Xã Nậm Hàng|Xã Thu Lũm|Xã Pa Ủ|Xã Mường Tè|Xã Mù Cả|Xã Hua Bum|Xã Tà Tổng|Xã Bum Nưa|Xã Mường Mô|Xã Sìn Hồ|Xã Lê Lợi|Xã Pa Tần|Xã Hồng Thu|Xã Nậm Tăm|Xã Tủa Sín Chải|Xã Pu Sam Cáp|Xã Nậm Mạ|Xã Nậm Cuổi|Xã Phong Thổ|Xã Sì Lở Lầu|Xã Dào San|Xã Khổng Lào|Xã Than Uyên|Xã Tân Uyên|Xã Mường Khoa|Xã Nậm Sỏ|Xã Pắc Ta|Xã Mường Than|Xã Mường Kim|Xã Khoen On
Sơn La	Phường Tô Hiệu|Phường Chiềng An|Phường Chiềng Cơi|Phường Chiềng Sinh|Xã Mường Chiên|Xã Mường Giôn|Xã Quỳnh Nhai|Xã Mường Sại|Xã Thuận Châu|Xã Bình Thuận|Xã Mường É|Xã Chiềng La|Xã Mường Khiêng|Xã Mường Bám|Xã Long Hẹ|Xã Co Mạ|Xã Nậm Lầu|Xã Muổi Nọi|Xã Mường La|Xã Chiềng Lao|Xã Ngọc Chiến|Xã Mường Bú|Xã Chiềng Hoa|Xã Bắc Yên|Xã Xím Vàng|Xã Tà Xùa|Xã Pắc Ngà|Xã Tạ Khoa|Xã Chiềng Sại|Xã Suối Tọ|Xã Mường Cơi|Xã Phù Yên|Xã Gia Phù|Xã Mường Bang|Xã Tường Hạ|Xã Kim Bon|Xã Tân Phong|Phường Mộc Sơn|Phường Mộc Châu|Phường Thảo Nguyên|Xã Chiềng Sơn|Xã Tân Yên|Xã Đoàn Kết|Xã Song Khủa|Xã Tô Múa|Phường Vân Sơn|Xã Lóng Sập|Xã Vân Hồ|Xã Xuân Nha|Xã Yên Châu|Xã Chiềng Hặc|Xã Yên Sơn|Xã Lóng Phiêng|Xã Phiêng Khoài|Xã Mai Sơn|Xã Chiềng Sung|Xã Mường Chanh|Xã Chiềng Mung|Xã Chiềng Mai|Xã Tà Hộc|Xã Phiêng Cằm|Xã Phiêng Pằn|Xã Sông Mã|Xã Bó Sinh|Xã Mường Lầm|Xã Nậm Ty|Xã Chiềng Sơ|Xã Chiềng Khoong|Xã Huổi Một|Xã Mường Hung|Xã Chiềng Khương|Xã Púng Bánh|Xã Sốp Cộp|Xã Mường Lèo|Xã Mường Lạn
Lào Cai	Phường Lào Cai|Phường Cam Đường|Xã Hợp Thành|Xã Bát Xát|Xã A Mú Sung|Xã Trịnh Tường|Xã Y Tý|Xã Dền Sáng|Xã Bản Xèo|Xã Mường Hum|Xã Cốc San|Xã Pha Long|Xã Mường Khương|Xã Cao Sơn|Xã Bản Lầu|Xã Si Ma Cai|Xã Sín Chéng|Xã Bắc Hà|Xã Tả Củ Tỷ|Xã Lùng Phình|Xã Bản Liền|Xã Bảo Nhai|Xã Cốc Lầu|Xã Phong Hải|Xã Bảo Thắng|Xã Tằng Loỏng|Xã Gia Phú|Xã Xuân Quang|Xã Bảo Yên|Xã Nghĩa Đô|Xã Xuân Hòa|Xã Thượng Hà|Xã Bảo Hà|Xã Phúc Khánh|Xã Ngũ Chỉ Sơn|Phường Sa Pa|Xã Tả Phìn|Xã Tả Van|Xã Mường Bo|Xã Bản Hồ|Xã Võ Lao|Xã Nậm Chày|Xã Văn Bàn|Xã Nậm Xé|Xã Chiềng Ken|Xã Khánh Yên|Xã Dương Quỳ|Xã Minh Lương|Phường Yên Bái|Phường Nam Cường|Phường Văn Phú|Phường Nghĩa Lộ|Xã Lục Yên|Xã Lâm Thượng|Xã Tân Lĩnh|Xã Khánh Hòa|Xã Mường Lai|Xã Phúc Lợi|Xã Mậu A|Xã Lâm Giang|Xã Châu Quế|Xã Đông Cuông|Xã Phong Dụ Hạ|Xã Phong Dụ Thượng|Xã Tân Hợp|Xã Xuân Ái|Xã Mỏ Vàng|Xã Mù Cang Chải|Xã Nậm Có|Xã Khao Mang|Xã Lao Chải|Xã Chế Tạo|Xã Púng Luông|Xã Trấn Yên|Xã Quy Mông|Xã Lương Thịnh|Phường Âu Lâu|Xã Việt Hồng|Xã Hưng Khánh|Xã Hạnh Phúc|Xã Tà Xi Láng|Xã Trạm Tấu|Xã Phình Hồ|Xã Tú Lệ|Xã Gia Hội|Xã Sơn Lương|Xã Liên Sơn|Phường Trung Tâm|Xã Văn Chấn|Phường Cầu Thia|Xã Cát Thịnh|Xã Chấn Thịnh|Xã Thượng Bằng La|Xã Nghĩa Tâm|Xã Yên Bình|Xã Thác Bà|Xã Cảm Nhân|Xã Yên Thành|Xã Bảo Ái
Thái Nguyên	Phường Đức Xuân|Phường Bắc Kạn|Xã Phong Quang|Xã Bằng Thành|Xã Cao Minh|Xã Nghiên Loan|Xã Phúc Lộc|Xã Ba Bể|Xã Chợ Rã|Xã Thượng Minh|Xã Đồng Phúc|Xã Nà Phặc|Xã Bằng Vân|Xã Ngân Sơn|Xã Thượng Quan|Xã Hiệp Lực|Xã Phủ Thông|Xã Vĩnh Thông|Xã Cẩm Giàng|Xã Bạch Thông|Xã Chợ Đồn|Xã Nam Cường|Xã Quảng Bạch|Xã Yên Thịnh|Xã Nghĩa Tá|Xã Yên Phong|Xã Chợ Mới|Xã Thanh Mai|Xã Tân Kỳ|Xã Thanh Thịnh|Xã Yên Bình|Xã Văn Lang|Xã Cường Lợi|Xã Na Rì|Xã Trần Phú|Xã Côn Minh|Xã Xuân Dương|Phường Phan Đình Phùng|Phường Quyết Thắng|Phường Gia Sàng|Phường Quan Triều|Xã Đại Phúc|Phường Tích Lương|Xã Tân Cương|Phường Sông Công|Phường Bách Quang|Phường Bá Xuyên|Xã Lam Vỹ|Xã Kim Phượng|Xã Phượng Tiến|Xã Định Hóa|Xã Trung Hội|Xã Bình Yên|Xã Phú Đình|Xã Bình Thành|Xã Phú Lương|Xã Yên Trạch|Xã Hợp Thành|Xã Vô Tranh|Xã Trại Cau|Xã Văn Lăng|Xã Quang Sơn|Xã Văn Hán|Xã Đồng Hỷ|Xã Nam Hòa|Phường Linh Sơn|Xã Võ Nhai|Xã Sảng Mộc|Xã Nghinh Tường|Xã Thần Sa|Xã La Hiên|Xã Tràng Xá|Xã Dân Tiến|Xã Phú Xuyên|Xã Đức Lương|Xã Phú Lạc|Xã Phú Thịnh|Xã An Khánh|Xã La Bằng|Xã Đại Từ|Xã Vạn Phú|Xã Quân Chu|Phường Phúc Thuận|Phường Phổ Yên|Xã Thành Công|Phường Vạn Xuân|Phường Trung Thành|Xã Phú Bình|Xã Tân Khánh|Xã Tân Thành|Xã Điềm Thụy|Xã Kha Sơn
Lạng Sơn	Phường Đông Kinh|Phường Lương Văn Tri|Phường Tam Thanh|Xã Đoàn Kết|Xã Quốc Khánh|Xã Tân Tiến|Xã Kháng Chiến|Xã Thất Khê|Xã Tràng Định|Xã Quốc Việt|Xã Hoa Thám|Xã Quý Hòa|Xã Hồng Phong|Xã Thiện Hòa|Xã Thiện Thuật|Xã Thiện Long|Xã Bình Gia|Xã Tân Văn|Xã Na Sầm|Xã Thụy Hùng|Xã Hội Hoan|Xã Văn Lãng|Xã Hoàng Văn Thụ|Xã Đồng Đăng|Phường Kỳ Lừa|Xã Ba Sơn|Xã Cao Lộc|Xã Công Sơn|Xã Văn Quan|Xã Điềm He|Xã Khánh Khê|Xã Yên Phúc|Xã Tri Lễ|Xã Tân Đoàn|xã Bắc Sơn|Xã Tân Tri|Xã Hưng Vũ|Xã Vũ Lễ|Xã Vũ Lăng|Xã Nhất Hòa|Xã Hữu Lũng|Xã Yên Bình|Xã Hữu Liên|Xã Vân Nham|Xã Cai Kinh|Xã Thiện Tân|Xã Tân Thành|Xã Tuấn Sơn|Xã Chi Lăng|Xã Bằng Mạc|Xã Chiến Thắng|Xã Nhân Lý|Xã Vạn Linh|Xã Quan Sơn|Xã Na Dương|Xã Lộc Bình|Xã Mẫu Sơn|Xã Khuất Xá|Xã Thống Nhất|Xã Lợi Bác|Xã Xuân Dương|Xã Đình Lập|Xã Thái Bình|Xã Kiên Mộc|Xã Châu Sơn
Quảng Ninh	Phường Hà Tu|Phường Cao Xanh|Phường Việt Hưng|Phường Bãi Cháy|Phường Hà Lầm|Phường Hồng Gai|Phường Hạ Long|Phường Tuần Châu|Phường Móng Cái 2|Phường Móng Cái 1|Xã Hải Sơn|Xã Hải Ninh|Phường Móng Cái 3|Xã Vĩnh Thực|Phường Mông Dương|Phường Quang Hanh|Phường Cửa Ông|Phường Cẩm Phả|Xã Hải Hòa|Phường Uông Bí|Phường Vàng Danh|Phường Yên Tử|Xã Bình Liêu|Xã Hoành Mô|Xã Lục Hồn|Xã Tiên Yên|Xã Điền Xá|Xã Đông Ngũ|Xã Hải Lạng|Xã Đầm Hà|Xã Quảng Tân|Xã Quảng Hà|Xã Quảng Đức|Xã Đường Hoa|Xã Cái Chiên|Xã Ba Chẽ|Xã Kỳ Thượng|Xã Lương Minh|Đặc khu Vân Đồn|Phường Hoành Bồ|Xã Quảng La|Xã Thống Nhất|Phường Mạo Khê|Phường Bình Khê|Phường An Sinh|Phường Đông Triều|Phường Hoàng Quế|Phường Quảng Yên|Phường Đông Mai|Phường Hiệp Hòa|Phường Hà An|Phường Liên Hòa|Phường Phong Cốc|Đặc khu Cô Tô
Bắc Ninh	Phường Bắc Giang|Phường Đa Mai|Xã Xuân Lương|Xã Tam Tiến|Xã Đồng Kỳ|Xã Yên Thế|Xã Bố Hạ|Xã Nhã Nam|Xã Phúc Hòa|Xã Quang Trung|Xã Tân Yên|Xã Ngọc Thiện|Xã Lạng Giang|Xã Tiên Lục|Xã Kép|Xã Mỹ Thái|Xã Tân Dĩnh|Xã Lục Nam|Xã Đông Phú|Xã Bảo Đài|Xã Nghĩa Phương|Xã Trường Sơn|Xã Lục Sơn|Xã Bắc Lũng|Xã Cẩm Lý|Phường Chũ|Xã Tân Sơn|Xã Sa Lý|Xã Biên Sơn|Xã Sơn Hải|Xã Kiên Lao|Xã Biển Động|Xã Lục Ngạn|Xã Đèo Gia|Xã Nam Dương|Phường Phượng Sơn|Xã Sơn Động|Xã Tây Yên Tử|Xã Vân Sơn|Xã Đại Sơn|Xã Yên Định|Xã An Lạc|Xã Tuấn Đạo|Xã Dương Hưu|Phường Yên Dũng|Phường Tân An|Phường Tiền Phong|Phường Tân Tiến|Xã Đồng Việt|Phường Cảnh Thụy|Phường Tự Lạn|Phường Việt Yên|Phường Nếnh|Phường Vân Hà|Xã Hoàng Vân|Xã Hiệp Hoà|Xã Hợp Thịnh|Xã Xuân Cẩm|Phường Vũ Ninh|Phường Kinh Bắc|Phường Võ Cường|Xã Yên Phong|Xã Tam Giang|Xã Yên Trung|Xã Tam Đa|Xã Văn Môn|Phường Quế Võ|Phường Nhân Hòa|Phường Phương Liễu|Phường Nam Sơn|Xã Phù Lãng|Phường Bồng Lai|Phường Đào Viên|Xã Chi Lăng|Xã Tiên Du|Phường Hạp Lĩnh|Xã Liên Bão|Xã Đại Đồng|Xã Tân Chi|Xã Phật Tích|Phường Từ Sơn|Phường Tam Sơn|Phường Phù Khê|Phường Đồng Nguyên|Phường Thuận Thành|Phường Mão Điền|Phường Trí Quả|Phường Trạm Lộ|Phường Song Liễu|Phường Ninh Xá|Xã Gia Bình|Xã Cao Đức|Xã Đại Lai|Xã Nhân Thắng|Xã Đông Cứu|Xã Lương Tài|Xã Trung Kênh|Xã Trung Chính|Xã Lâm Thao
Phú Thọ	Phường Tân Hòa|Phường Hòa Bình|Phường Thống Nhất|Xã Đà Bắc|Xã Đức Nhàn|Xã Tân Pheo|Xã Quy Đức|Xã Cao Sơn|Xã Tiền Phong|Phường Kỳ Sơn|Xã Thịnh Minh|Xã Lương Sơn|Xã Liên Sơn|Xã Kim Bôi|Xã Nật Sơn|Xã Mường Động|Xã Cao Dương|Xã Hợp Kim|Xã Dũng Tiến|Xã Cao Phong|Xã Thung Nai|Xã Mường Thàng|Xã Tân Lạc|Xã Mường Hoa|Xã Vân Sơn|Xã Mường Bi|Xã Toàn Thắng|Xã Mai Châu|Xã Tân Mai|Xã Pà Cò|Xã Bao La|Xã Mai Hạ|Xã Lạc Sơn|Xã Mường Vang|Xã Nhân Nghĩa|Xã Thượng Cốc|Xã Yên Phú|Xã Quyết Thắng|Xã Ngọc Sơn|Xã Đại Đồng|Xã Yên Thủy|Xã Lạc Lương|Xã Yên Trị|Xã Lạc Thủy|Xã An Nghĩa|Xã An Bình|Phường Nông Trang|Phường Việt Trì|Phường Thanh Miếu|Phường Vân Phú|Phường Phú Thọ|Phường Âu Cơ|Phường Phong Châu|Xã Đoan Hùng|Xã Bằng Luân|Xã Chí Đám|Xã Tây Cốc|Xã Chân Mộng|Xã Hạ Hòa|Xã Đan Thượng|Xã Hiền Lương|Xã Yên Kỳ|Xã Văn Lang|Xã Vĩnh Chân|Xã Thanh Ba|Xã Quảng Yên|Xã Hoàng Cương|Xã Đông Thành|Xã Chí Tiên|Xã Liên Minh|Xã Phù Ninh|Xã Phú Mỹ|Xã Trạm Thản|Xã Dân Chủ|Xã Bình Phú|Xã Yên Lập|Xã Sơn Lương|Xã Xuân Viên|Xã Trung Sơn|Xã Thượng Long|Xã Minh Hòa|Xã Cẩm Khê|Xã Tiên Lương|Xã Vân Bán|Xã Phú Khê|Xã Hùng Việt|Xã Đồng Lương|Xã Tam Nông|Xã Hiền Quan|Xã Vạn Xuân|Xã Thọ Văn|Xã Lâm Thao|Xã Xuân Lũng|Xã Hy Cương|Xã Phùng Nguyên|Xã Bản Nguyên|Xã Thanh Sơn|Xã Thu Cúc|Xã Lai Đồng|Xã Tân Sơn|Xã Võ Miếu|Xã Xuân Đài|Xã Minh Đài|Xã Văn Miếu|Xã Cự Đồng|Xã Long Cốc|Xã Hương Cần|Xã Khả Cửu|Xã Yên Sơn|Xã Đào Xá|Xã Thanh Thủy|Xã Tu Vũ|Phường Vĩnh Yên|Phường Vĩnh Phúc|Phường Phúc Yên|Phường Xuân Hòa|Xã Lập Thạch|Xã Hợp Lý|Xã Yên Lãng|Xã Hải Lựu|Xã Thái Hòa|Xã Liên Hòa|Xã Tam Sơn|Xã Tiên Lữ|Xã Sông Lô|Xã Sơn Đông|Xã Tam Dương|Xã Tam Dương Bắc|Xã Hoàng An|Xã Hội Thịnh|Xã Tam Đảo|Xã Đạo Trù|Xã Đại Đình|Xã Bình Nguyên|Xã Bình Tuyền|Xã Bình Xuyên|Xã Xuân Lãng|Xã Yên Lạc|Xã Tề Lỗ|Xã Tam Hồng|Xã Nguyệt Đức|Xã Liên Châu|Xã Vĩnh Tường|Xã Vĩnh An|Xã Vĩnh Hưng|Xã Vĩnh Thành|Xã Thổ Tang|Xã Vĩnh Phú
Hải Phòng	Phường Thành Đông|Phường Hải Dương|Phường Lê Thanh Nghị|Phường Tân Hưng|Phường Việt Hòa|Phường Chí Linh|Phường Chu Văn An|Phường Nguyễn Trãi|Phường Trần Hưng Đạo|Phường Trần Nhân Tông|Phường Lê Đại Hành|Xã Nam Sách|Xã Hợp Tiến|Xã Trần Phú|Xã Thái Tân|Xã An Phú|Phường Ái Quốc|Phường Kinh Môn|Phường Bắc An Phụ|Xã Nam An Phụ|Phường Nhị Chiểu|Phường Phạm Sư Mạnh|Phường Trần Liễu|Phường Nguyễn Đại Năng|Xã Phú Thái|Xã Lai Khê|Xã An Thành|Xã Kim Thành|Xã Thanh Hà|Xã Hà Bắc|Phường Nam Đồng|Xã Hà Nam|Xã Hà Tây|Xã Hà Đông|Xã Cẩm Giang|Phường Tứ Minh|Xã Cẩm Giàng|Xã Tuệ Tĩnh|Xã Mao Điền|Xã Kẻ Sặt|Xã Bình Giang|Xã Đường An|Xã Thượng Hồng|Xã Gia Lộc|Phường Thạch Khôi|Xã Yết Kiêu|Xã Gia Phúc|Xã Trường Tân|Xã Tứ Kỳ|Xã Đại Sơn|Xã Tân Kỳ|Xã Chí Minh|Xã Lạc Phượng|Xã Nguyên Giáp|Xã Vĩnh Lại|Xã Tân An|Xã Ninh Giang|Xã Hồng Châu|Xã Khúc Thừa Dụ|Xã Thanh Miện|Xã Nguyễn Lương Bằng|Xã Bắc Thanh Miện|Xã Hải Hưng|Xã Nam Thanh Miện|Phường Hồng Bàng|Phường Ngô Quyền|Phường Gia Viên|Phường Lê Chân|Phường An Biên|Phường Đông Hải|Phường Hải An|Phường Kiến An|Phường Phù Liễn|Phường Đồ Sơn|Phường Bạch Đằng|Phường Lưu Kiếm|Xã Việt Khê|Phường Lê Ích Mộc|Phường Hòa Bình|Phường Nam Triệu|Phường Thiên Hương|Phường Thủy Nguyên|Phường An Dương|Phường An Phong|Phường Hồng An|Phường An Hải|Xã An Lão|Xã An Trường|Xã An Quang|Xã An Khánh|Xã An Hưng|Xã Kiến Thụy|Phường Hưng Đạo|Phường Dương Kinh|Xã Nghi Dương|Xã Kiến Minh|Xã Kiến Hưng|Phường Nam Đồ Sơn|Xã Kiến Hải|Xã Tiên Lãng|Xã Quyết Thắng|Xã Tân Minh|Xã Tiên Minh|Xã Chấn Hưng|Xã Hùng Thắng|Xã Vĩnh Bảo|Xã Vĩnh Thịnh|Xã Vĩnh Thuận|Xã Vĩnh Hòa|Xã Vĩnh Hải|Xã Vĩnh Am|Xã Nguyễn Bỉnh Khiêm|Đặc khu Cát Hải|Đặc khu Bạch Long Vĩ
Hưng Yên	Phường Phố Hiến|Xã Tân Hưng|Phường Hồng Châu|Phường Sơn Nam|Xã Lạc Đạo|Xã Đại Đồng|Xã Như Quỳnh|Xã Văn Giang|Xã Phụng Công|Xã Nghĩa Trụ|Xã Mễ Sở|Xã Nguyễn Văn Linh|Xã Hoàn Long|Xã Yên Mỹ|Xã Việt Yên|Phường Mỹ Hào|Phường Thượng Hồng|Phường Đường Hào|Xã Ân Thi|Xã Phạm Ngũ Lão|Xã Xuân Trúc|Xã Nguyễn Trãi|Xã Hồng Quang|Xã Khoái Châu|Xã Triệu Việt Vương|Xã Việt Tiến|Xã Châu Ninh|Xã Chí Minh|Xã Lương Bằng|Xã Nghĩa Dân|Xã Đức Hợp|Xã Hiệp Cường|Xã Hoàng Hoa Thám|Xã Tiên Hoa|Xã Tiên Lữ|Xã Quang Hưng|Xã Đoàn Đào|Xã Tiên Tiến|Xã Tống Trân|Phường Trần Hưng Đạo|Phường Trần Lãm|Phường Vũ Phúc|Xã Quỳnh Phụ|Xã A Sào|Xã Minh Thọ|Xã Ngọc Lâm|Xã Phụ Dực|Xã Đồng Bằng|Xã Nguyễn Du|Xã Quỳnh An|Xã Tân Tiến|Xã Hưng Hà|Xã Ngự Thiên|Xã Long Hưng|Xã Diên Hà|Xã Thần Khê|Xã Tiên La|Xã Lê Quý Đôn|Xã Hồng Minh|Xã Đông Hưng|Xã Bắc Đông Hưng|Xã Bắc Tiên Hưng|Xã Đông Tiên Hưng|Xã Bắc Đông Quan|Xã Tiên Hưng|Xã Nam Tiên Hưng|Xã Nam Đông Hưng|Xã Đông Quan|Phường Trà Lý|Xã Thái Thụy|Xã Tây Thụy Anh|Xã Bắc Thụy Anh|Xã Đông Thụy Anh|Xã Thụy Anh|Xã Nam Thụy Anh|Xã Bắc Thái Ninh|Xã Tây Thái Ninh|Xã Thái Ninh|Xã Đông Thái Ninh|Xã Nam Thái Ninh|Xã Tiền Hải|Xã Đông Tiền Hải|Xã Đồng Châu|Xã Ái Quốc|Xã Tây Tiền Hải|Xã Nam Cường|Xã Nam Tiền Hải|Xã Hưng Phú|Xã Kiến Xương|Xã Trà Giang|Xã Bình Nguyên|Xã Lê Lợi|Xã Quang Lịch|Xã Vũ Quý|Xã Hồng Vũ|Xã Bình Thanh|Xã Bình Định|Xã Vũ Thư|Xã Vạn Xuân|Xã Thư Trì|Phường Thái Bình|Xã Tân Thuận|Xã Thư Vũ|Xã Vũ Tiên
Ninh Bình	Phường Phủ Lý|Phường Phù Vân|Phường Châu Sơn|Phường Duy Tiên|Phường Duy Tân|Phường Duy Hà|Phường Đồng Văn|Phường Tiên Sơn|Phường Hà Nam|Phường Kim Bảng|Phường Lê Hồ|Phường Nguyễn Uý|Phường Kim Thanh|Phường Tam Chúc|Phường Lý Thường Kiệt|Phường Liêm Tuyền|Xã Liêm Hà|Xã Tân Thanh|Xã Thanh Bình|Xã Thanh Lâm|Xã Thanh Liêm|Xã Bình Mỹ|Xã Bình Lục|Xã Bình Giang|Xã Bình An|Xã Bình Sơn|Xã Lý Nhân|Xã Bắc Lý|Xã Nam Xang|Xã Trần Thương|Xã Vĩnh Trụ|Xã Nhân Hà|Xã Nam Lý|Phường Nam Định|Phường Thiên Trường|Phường Đông A|Phường Thành Nam|Phường Mỹ Lộc|Xã Vụ Bản|Xã Minh Tân|Xã Hiển Khánh|Phường Trường Thi|Xã Liên Minh|Xã Ý Yên|Xã Tân Minh|Xã Phong Doanh|Xã Vũ Dương|Xã Vạn Thắng|Xã Yên Cường|Xã Yên Đồng|Xã Nghĩa Hưng|Xã Rạng Đông|Xã Đồng Thịnh|Xã Nghĩa Sơn|Xã Hồng Phong|Xã Quỹ Nhất|Xã Nghĩa Lâm|Xã Nam Trực|Phường Vị Khê|Phường Hồng Quang|Xã Nam Hồng|Xã Nam Ninh|Xã Nam Minh|Xã Nam Đồng|Xã Cổ Lễ|Xã Ninh Giang|Xã Trực Ninh|Xã Cát Thành|Xã Quang Hưng|Xã Minh Thái|Xã Ninh Cường|Xã Xuân Trường|Xã Xuân Hồng|Xã Xuân Giang|Xã Xuân Hưng|Xã Giao Minh|Xã Giao Thuỷ|Xã Giao Hưng|Xã Giao Hoà|Xã Giao Bình|Xã Giao Phúc|Xã Giao Ninh|Xã Hải Hậu|Xã Hải Tiến|Xã Hải Thịnh|Xã Hải Anh|Xã Hải Hưng|Xã Hải An|Xã Hải Quang|Xã Hải Xuân|Phường Hoa Lư|Phường Nam Hoa Lư|Phường Tam Điệp|Phường Trung Sơn|Phường Yên Sơn|Xã Gia Lâm|Xã Gia Tường|Xã Cúc Phương|Xã Phú Sơn|Xã Nho Quan|Xã Thanh Sơn|Xã Quỳnh Lưu|Xã Phú Long|Xã Gia Viễn|Xã Gia Hưng|Xã Gia Vân|Xã Gia Trấn|Xã Đại Hoàng|Xã Gia Phong|Phường Tây Hoa Lư|Xã Yên Khánh|Xã Khánh Thiện|Phường Đông Hoa Lư|Xã Khánh Trung|Xã Khánh Nhạc|Xã Khánh Hội|Xã Phát Diệm|Xã Bình Minh|Xã Kim Sơn|Xã Quang Thiện|Xã Chất Bình|Xã Lai Thành|Xã Định Hóa|Xã Kim Đông|Xã Yên Mô|Phường Yên Thắng|Xã Yên Từ|Xã Yên Mạc|Xã Đồng Thái
Thanh Hóa	Phường Hàm Rồng|Phường Hạc Thành|Phường Bỉm Sơn|Phường Quang Trung|Xã Mường Lát|Xã Tam Chung|Xã Mường Lý|Xã Trung Lý|Xã Quang Chiểu|Xã Pù Nhi|Xã Nhi Sơn|Xã Mường Chanh|Xã Hồi Xuân|Xã Trung Thành|Xã Trung Sơn|Xã Phú Lệ|Xã Phú Xuân|Xã Hiền Kiệt|Xã Nam Xuân|Xã Thiên Phủ|Xã Bá Thước|Xã Điền Quang|Xã Điền Lư|Xã Quý Lương|Xã Pù Luông|Xã Cổ Lũng|Xã Văn Nho|Xã Thiết Ống|Xã Trung Hạ|Xã Tam Thanh|Xã Sơn Thủy|Xã Na Mèo|Xã Quan Sơn|Xã Tam Lư|Xã Sơn Điện|Xã Mường Mìn|Xã Yên Khương|Xã Yên Thắng|Xã Giao An|Xã Văn Phú|Xã Linh Sơn|Xã Đồng Lương|Xã Ngọc Lặc|Xã Thạch Lập|Xã Ngọc Liên|Xã Nguyệt Ấn|Xã Kiên Thọ|Xã Minh Sơn|Xã Cẩm Thủy|Xã Cẩm Thạch|Xã Cẩm Tú|Xã Cẩm Vân|Xã Cẩm Tân|Xã Kim Tân|Xã Vân Du|Xã Thạch Quảng|Xã Thạch Bình|Xã Thành Vinh|Xã Ngọc Trạo|Xã Hà Trung|Xã Hà Long|Xã Hoạt Giang|Xã Lĩnh Toại|Xã Tống Sơn|Xã Vĩnh Lộc|Xã Tây Đô|Xã Biện Thượng|Xã Yên Phú|Xã Quý Lộc|Xã Yên Trường|Xã Yên Ninh|Xã Định Hòa|Xã Định Tân|Xã Yên Định|Xã Thọ Xuân|Xã Thọ Long|Xã Xuân Hòa|Xã Lam Sơn|Xã Sao Vàng|Xã Thọ Lập|Xã Xuân Tín|Xã Xuân Lập|Xã Bát Mọt|Xã Yên Nhân|Xã Vạn Xuân|Xã Lương Sơn|Xã Luận Thành|Xã Thắng Lộc|Xã Thường Xuân|Xã Xuân Chinh|Xã Tân Thành|Xã Triệu Sơn|Xã Thọ Bình|Xã Hợp Tiến|Xã Tân Ninh|Xã Đồng Tiến|Xã Thọ Ngọc|Xã Thọ Phú|Xã An Nông|Xã Thiệu Hóa|Xã Thiệu Tiến|Xã Thiệu Quang|Xã Thiệu Toán|Xã Thiệu Trung|Phường Đông Tiến|Xã Hoằng Hóa|Xã Hoằng Giang|Xã Hoằng Phú|Xã Hoằng Sơn|Phường Nguyệt Viên|Xã Hoằng Lộc|Xã Hoằng Châu|Xã Hoằng Tiến|Xã Hoằng Thanh|Xã Hậu Lộc|Xã Triệu Lộc|Xã Đông Thành|Xã Hoa Lộc|Xã Vạn Lộc|Xã Nga Sơn|Xã Tân Tiến|Xã Nga Thắng|Xã Hồ Vương|Xã Nga An|Xã Ba Đình|Xã Như Xuân|Xã Xuân Bình|Xã Hóa Quỳ|Xã Thanh Phong|Xã Thanh Quân|Xã Thượng Ninh|Xã Như Thanh|Xã Xuân Du|Xã Mậu Lâm|Xã Xuân Thái|Xã Yên Thọ|Xã Thanh Kỳ|Xã Nông Cống|Xã Trung Chính|Xã Thắng Lợi|Xã Thăng Bình|Xã Trường Văn|Xã Tượng Lĩnh|Xã Công Chính|Phường Đông Sơn|Phường Đông Quang|Xã Lưu Vệ|Xã Quảng Yên|Xã Quảng Chính|Xã Quảng Ngọc|Phường Nam Sầm Sơn|Phường Quảng Phú|Phường Sầm Sơn|Xã Quảng Ninh|Xã Quảng Bình|Xã Tiên Trang|Phường Tĩnh Gia|Phường Ngọc Sơn|Xã Các Sơn|Phường Tân Dân|Phường Hải Lĩnh|Phường Đào Duy Từ|Phường Trúc Lâm|Xã Trường Lâm|Phường Hải Bình|Phường Nghi Sơn
Nghệ An	Phường Thành Vinh|Phường Trường Vinh|Phường Vinh Phú|Phường Vinh Lộc|Phường Cửa Lò|Xã Quế Phong|Xã Thông Thụ|Xã Tiền Phong|Xã Tri Lễ|Xã Mường Quàng|Xã Quỳ Châu|Xã Châu Tiến|Xã Hùng Chân|Xã Châu Bình|Xã Mường Xén|Xã Mỹ Lý|Xã Bắc Lý|Xã Keng Đu|Xã Huồi Tụ|Xã Mường Lống|Xã Na Loi|Xã Nậm Cắn|Xã Hữu Kiệm|Xã Chiêu Lưu|Xã Mường Típ|Xã Na Ngoi|Xã Tương Dương|Xã Nhôn Mai|Xã Hữu Khuông|Xã Nga My|Xã Lượng Minh|Xã Yên Hòa|Xã Yên Na|Xã Tam Quang|Xã Tam Thái|Phường Thái Hòa|Xã Nghĩa Đàn|Xã Nghĩa Lâm|Xã Nghĩa Thọ|Xã Nghĩa Hưng|Xã Nghĩa Mai|Phường Tây Hiếu|Xã Đông Hiếu|Xã Nghĩa Lộc|Xã Nghĩa Khánh|Xã Quỳ Hợp|Xã Châu Hồng|Xã Châu Lộc|Xã Tam Hợp|Xã Minh Hợp|Xã Mường Ham|Xã Mường Chọng|Phường Hoàng Mai|Phường Quỳnh Mai|Phường Tân Mai|Xã Quỳnh Văn|Xã Quỳnh Tam|Xã Quỳnh Sơn|Xã Quỳnh Anh|Xã Quỳnh Lưu|Xã Quỳnh Phú|Xã Quỳnh Thắng|Xã Bình Chuẩn|Xã Mậu Thạch|Xã Cam Phục|Xã Châu Khê|Xã Con Cuông|Xã Môn Sơn|Xã Tân Kỳ|Xã Tân Phú|Xã Giai Xuân|Xã Nghĩa Đồng|Xã Tiên Đồng|Xã Tân An|Xã Nghĩa Hành|Xã Anh Sơn|Xã Thành Bình Thọ|Xã Nhân Hòa|Xã Vĩnh Tường|Xã Anh Sơn Đông|Xã Yên Xuân|Xã Hùng Châu|Xã Đức Châu|Xã Hải Châu|Xã Quảng Châu|Xã Diễn Châu|Xã Minh Châu|Xã An Châu|Xã Tân Châu|Xã Yên Thành|Xã Bình Minh|Xã Quang Đồng|Xã Giai Lạc|Xã Đông Thành|Xã Vân Du|Xã Quan Thành|Xã Hợp Minh|Xã Vân Tụ|Xã Bạch Ngọc|Xã Lương Sơn|Xã Đô Lương|Xã Văn Hiến|Xã Thuần Trung|Xã Bạch Hà|Xã Đại Đồng|Xã Hạnh Lâm|Xã Cát Ngạn|Xã Tam Đồng|Xã Sơn Lâm|Xã Hoa Quân|Xã Xuân Lâm|Xã Kim Bảng|Xã Bích Hào|Xã Nghi Lộc|Xã Hải Lộc|Xã Thần Lĩnh|Xã Văn Kiều|Xã Phúc Lộc|Xã Trung Lộc|Xã Đông Lộc|Phường Vinh Hưng|Xã Nam Đàn|Xã Đại Huệ|Xã Vạn An|Xã Kim Liên|Xã Thiên Nhẫn|Xã Hưng Nguyên|Xã Yên Trung|Xã Hưng Nguyên Nam|Xã Lam Thành
Hà Tĩnh	Phường Thành Sen|Phường Trần Phú|Phường Bắc Hồng Lĩnh|Phường Nam Hồng Lĩnh|Xã Hương Sơn|Xã Sơn Hồng|Xã Sơn Tiến|Xã Sơn Tây|Xã Sơn Giang|Xã Sơn Kim 1|Xã Sơn Kim 2|Xã Tứ Mỹ|Xã Kim Hoa|Xã Đức Thọ|Xã Đức Minh|Xã Đức Quang|Xã Đức Thịnh|Xã Đức Đồng|Xã Vũ Quang|Xã Mai Hoa|Xã Thượng Đức|Xã Nghi Xuân|Xã Đan Hải|Xã Tiên Điền|Xã Cổ Đạm|Xã Can Lộc|Xã Hồng Lộc|Xã Tùng Lộc|Xã Trường Lưu|Xã Gia Hanh|Xã Xuân Lộc|Xã Đồng Lộc|Xã Hương Khê|Xã Hà Linh|Xã Hương Bình|Xã Hương Phố|Xã Hương Xuân|Xã Phúc Trạch|Xã Hương Đô|Xã Thạch Hà|Xã Lộc Hà|Xã Mai Phụ|Xã Đông Kinh|Xã Việt Xuyên|Xã Thạch Khê|Xã Đồng Tiến|Xã Thạch Lạc|Xã Toàn Lưu|Phường Hà Huy Tập|Xã Thạch Xuân|Xã Cẩm Xuyên|Xã Thiên Cầm|Xã Yên Hòa|Xã Cẩm Bình|Xã Cẩm Hưng|Xã Cẩm Duệ|Xã Cẩm Trung|Xã Cẩm Lạc|Phường Sông Trí|Xã Kỳ Xuân|Xã Kỳ Anh|Phường Hải Ninh|Xã Kỳ Văn|Xã Kỳ Khang|Xã Kỳ Hoa|Phường Vũng Áng|Phường Hoành Sơn|Xã Kỳ Lạc|Xã Kỳ Thượng
Quảng Trị	Phường Đồng Thuận|Phường Đồng Sơn|Phường Đồng Hới|Xã Minh Hóa|Xã Dân Hóa|Xã Tân Thành|Xã Kim Điền|Xã Kim Phú|Xã Đồng Lê|Xã Tuyên Sơn|Xã Tuyên Lâm|Xã Tuyên Phú|Xã Tuyên Bình|Xã Tuyên Hóa|Phường Ba Đồn|Xã Phú Trạch|Xã Trung Thuần|Xã Hòa Trạch|Xã Tân Gianh|Xã Quảng Trạch|Phường Bắc Gianh|Xã Nam Ba Đồn|Xã Nam Gianh|Xã Hoàn Lão|Xã Bắc Trạch|Xã Phong Nha|Xã Bố Trạch|Xã Thượng Trạch|Xã Đông Trạch|Xã Nam Trạch|Xã Trường Sơn|Xã Quảng Ninh|Xã Ninh Châu|Xã Trường Ninh|Xã Lệ Ninh|Xã Lệ Thủy|Xã Cam Hồng|Xã Sen Ngư|Xã Tân Mỹ|Xã Trường Phú|Xã Kim Ngân|Phường Đông Hà|Phường Nam Đông Hà|Phường Quảng Trị|Xã Vĩnh Linh|Xã Bến Quan|Xã Vĩnh Hoàng|Xã Vĩnh Thủy|Xã Cửa Tùng|Xã Khe Sanh|Xã Lao Bảo|Xã Hướng Lập|Xã Hướng Phùng|Xã Tân Lập|Xã A Dơi|Xã Lìa|Xã Gio Linh|Xã Cửa Việt|Xã Bến Hải|Xã Cồn Tiên|Xã Hướng Hiệp|Xã Đakrông|Xã Ba Lòng|Xã Tà Rụt|Xã La Lay|Xã Cam Lộ|Xã Hiếu Giang|Xã Triệu Phong|Xã Nam Cửa Việt|Xã Triệu Bình|Xã Triệu Cơ|Xã Ái Tử|Xã Diên Sanh|Xã Vĩnh Định|Xã Hải Lăng|Xã Nam Hải Lăng|Xã Mỹ Thủy|Đặc khu Cồn Cỏ
Huế	Phường Phú Xuân|Phường Kim Long|Phường Vỹ Dạ|Phường Thuận Hóa|Phường Hương An|Phường Thủy Xuân|Phường An Cựu|Phường Phong Điền|Phường Phong Phú|Phường Phong Dinh|Phường Phong Thái|Xã Quảng Điền|Phường Phong Quảng|Xã Đan Điền|Phường Thuận An|Phường Dương Nỗ|Xã Phú Hồ|Phường Mỹ Thượng|Xã Phú Vang|Xã Phú Vinh|Phường Phú Bài|Phường Thanh Thủy|Phường Hương Thủy|Phường Hương Trà|Phường Hóa Châu|Phường Kim Trà|Xã Bình Điền|Xã A Lưới 2|Xã A Lưới 5|Xã A Lưới 1|Xã A Lưới 3|Xã A Lưới 4|Xã Phú Lộc|Xã Vinh Lộc|Xã Hưng Lộc|Xã Chân Mây - Lăng Cô|Xã Lộc An|Xã Khe Tre|Xã Nam Đông|Xã Long Quảng
Đà Nẵng	Phường Hải Vân|Phường Liên Chiểu|Phường Hòa Khánh|Phường Thanh Khê|Phường Hải Châu|Phường Hòa Cường|Phường Cẩm Lệ|Phường Sơn Trà|Phường An Hải|Phường Ngũ Hành Sơn|Phường An Khê|Xã Bà Nà|Phường Hòa Xuân|Xã Hòa Vang|Xã Hòa Tiến|Đặc khu Hoàng Sa|Phường Bàn Thạch|Phường Tam Kỳ|Phường Hương Trà|Phường Quảng Phú|Xã Chiên Đàn|Xã Tây Hồ|Xã Phú Ninh|Phường Hội An Tây|Phường Hội An|Phường Hội An Đông|Xã Tân Hiệp|Xã Hùng Sơn|Xã Tây Giang|Xã Avương|Xã Đông Giang|Xã Sông Kôn|Xã Sông Vàng|Xã Bến Hiên|Xã Đại Lộc|Xã Thượng Đức|Xã Hà Nha|Xã Vu Gia|Xã Phú Thuận|Phường Điện Bàn|Phường Điện Bàn Bắc|Xã Điện Bàn Tây|Phường An Thắng|Phường Điện Bàn Đông|Xã Gò Nổi|Xã Nam Phước|Xã Thu Bồn|Xã Duy Xuyên|Xã Duy Nghĩa|Xã Quế Sơn|Xã Xuân Phú|Xã Nông Sơn|Xã Quế Sơn Trung|Xã Quế Phước|Xã Thạnh Mỹ|Xã La Êê|Xã La Dêê|Xã Nam Giang|Xã Bến Giằng|Xã Đắc Pring|Xã Khâm Đức|Xã Phước Hiệp|Xã Phước Năng|Xã Phước Chánh|Xã Phước Thành|Xã Việt An|Xã Phước Trà|Xã Hiệp Đức|Xã Thăng Bình|Xã Thăng An|Xã Đồng Dương|Xã Thăng Phú|Xã Thăng Trường|Xã Thăng Điền|Xã Tiên Phước|Xã Sơn Cẩm Hà|Xã Lãnh Ngọc|Xã Thạnh Bình|Xã Trà My|Xã Trà Liên|Xã Trà Đốc|Xã Trà Tân|Xã Trà Giáp|Xã Trà Leng|Xã Trà Tập|Xã Nam Trà My|Xã Trà Linh|Xã Trà Vân|Xã Núi Thành|Xã Tam Xuân|Xã Đức Phú|Xã Tam Anh|Xã Tam Hải|Xã Tam Mỹ
Quảng Ngãi	Phường Cẩm Thành|Phường Nghĩa Lộ|Xã An Phú|Xã Bình Sơn|Xã Vạn Tường|Xã Bình Minh|Xã Bình Chương|Xã Đông Sơn|Xã Trà Bồng|Xã Thanh Bồng|Xã Đông Trà Bồng|Xã Cà Đam|Xã Tây Trà|Xã Tây Trà Bồng|Phường Trương Quang Trọng|Xã Thọ Phong|Xã Trường Giang|Xã Ba Gia|Xã Tịnh Khê|Xã Sơn Tịnh|Xã Tư Nghĩa|Xã Vệ Giang|Xã Trà Giang|Xã Nghĩa Giang|Xã Sơn Hà|Xã Sơn Hạ|Xã Sơn Linh|Xã Sơn Thủy|Xã Sơn Kỳ|Xã Sơn Tây Thượng|Xã Sơn Tây|Xã Sơn Tây Hạ|Xã Sơn Mai|Xã Minh Long|Xã Nghĩa Hành|Xã Phước Giang|Xã Đình Cương|Xã Thiện Tín|Xã Mộ Đức|Xã Long Phụng|Xã Mỏ Cày|Xã Lân Phong|Phường Đức Phổ|Phường Trà Câu|Xã Nguyễn Nghiêm|Xã Khánh Cường|Phường Sa Huỳnh|Xã Ba Tơ|Xã Ba Vinh|Xã Ba Động|Xã Ba Dinh|Xã Đặng Thùy Trâm|Xã Ba Tô|Xã Ba Vì|Xã Ba Xa|Đặc khu Lý Sơn|Phường Đăk Cấm|Phường Kon Tum|Phường Đăk Bla|Xã Ngọk Bay|Xã Ia Chim|Xã Đăk Rơ Wa|Xã Đăk Pék|Xã Đăk Plô|Xã Xốp|Xã Ngọc Linh|Xã Đăk Long|Xã Đăk Môn|Xã Bờ Y|Xã Dục Nông|Xã Sa Loong|Xã Đăk Tô|Xã Đăk Sao|Xã Đăk Tờ Kan|Xã Tu Mơ Rông|Xã Ngọk Tụ|Xã Kon Đào|Xã Măng Ri|Xã Măng Bút|Xã Măng Đen|Xã Kon Plông|Xã Đăk Rve|Xã Đăk Kôi|Xã Kon Braih|Xã Đăk Hà|Xã Đăk Pxi|Xã Đăk Ui|Xã Đăk Mar|Xã Ngọk Réo|Xã Sa Thầy|Xã Rờ Kơi|Xã Sa Bình|Xã Ia Đal|Xã Mô Rai|Xã Ia Tơi|Xã Ya Ly
Gia Lai	Phường Quy Nhơn Bắc|Phường Quy Nhơn|Phường Quy Nhơn Tây|Phường Quy Nhơn Nam|Phường Quy Nhơn Đông|Xã Nhơn Châu|Xã An Lão|Xã An Vinh|Xã An Toàn|Xã An Hòa|Phường Tam Quan|Phường Bồng Sơn|Phường Hoài Nhơn Bắc|Phường Hoài Nhơn Tây|Phường Hoài Nhơn|Phường Hoài Nhơn Đông|Phường Hoài Nhơn Nam|Xã Hoài Ân|Xã Ân Hảo|Xã Vạn Đức|Xã Ân Tường|Xã Kim Sơn|Xã Phù Mỹ|Xã Bình Dương|Xã Phù Mỹ Bắc|Xã Phù Mỹ Đông|Xã Phù Mỹ Tây|Xã An Lương|Xã Phù Mỹ Nam|Xã Vĩnh Thạnh|Xã Vĩnh Sơn|Xã Vĩnh Thịnh|Xã Vĩnh Quang|Xã Tây Sơn|Xã Bình Hiệp|Xã Bình Khê|Xã Bình An|Xã Bình Phú|Xã Phù Cát|Xã Đề Gi|Xã Hội Sơn|Xã Hòa Hội|Xã Cát Tiến|Xã Xuân An|Xã Ngô Mây|Phường Bình Định|Phường An Nhơn|Phường An Nhơn Bắc|Phường An Nhơn Đông|Xã An Nhơn Tây|Phường An Nhơn Nam|Xã Tuy Phước|Xã Tuy Phước Bắc|Xã Tuy Phước Đông|Xã Tuy Phước Tây|Xã Vân Canh|Xã Canh Liên|Xã Canh Vinh|Phường Diên Hồng|Phường Pleiku|Phường Thống Nhất|Phường Hội Phú|Xã Biển Hồ|Phường An Phú|Xã Gào|Phường An Bình|Phường An Khê|Xã Cửu An|Xã Kbang|Xã Đak Rong|Xã Sơn Lang|Xã Krong|Xã Tơ Tung|Xã Kông Bơ La|Xã Đak Đoa|Xã Đak Sơmei|Xã Kon Gang|Xã Ia Băng|Xã KDang|Xã Chư Păh|Xã Ia Khươl|Xã Ia Ly|Xã Ia Phí|Xã Ia Grai|Xã Ia Hrung|Xã Ia Krái|Xã Ia O|Xã Ia Chia|Xã Mang Yang|Xã Ayun|Xã Hra|Xã Lơ Pang|Xã Kon Chiêng|Xã Kông Chro|Xã Chư Krey|Xã Ya Ma|Xã SRó|Xã Đăk Song|Xã Chơ Long|Xã Đức Cơ|Xã Ia Krêl|Xã Ia Dơk|Xã Ia Dom|Xã Ia Pnôn|Xã Ia Nan|Xã Chư Prông|Xã Bàu Cạn|Xã Ia Tôr|Xã Ia Boòng|Xã Ia Púch|Xã Ia Pia|Xã Ia Lâu|Xã Ia Mơ|Xã Chư Sê|Xã Chư Pưh|Xã Bờ Ngoong|Xã Al Bá|Xã Ia Hrú|Xã Ia Ko|Xã Ia Le|Xã Đak Pơ|Xã Ya Hội|Xã Pờ Tó|Xã Ia Pa|Xã Ia Tul|Xã Phú Thiện|Phường Ayun Pa|Xã Chư A Thai|Xã Ia Hiao|Xã Ia Rbol|Xã Ia Sao|Xã Phú Túc|Xã Ia Dreh|Xã Uar|Xã Ia Rsai
Khánh Hòa	Phường Bắc Nha Trang|Phường Nha Trang|Phường Tây Nha Trang|Phường Nam Nha Trang|Phường Bắc Cam Ranh|Phường Cam Ranh|Phường Ba Ngòi|Phường Cam Linh|Xã Cam Hiệp|Xã Cam Lâm|Xã Cam An|Xã Nam Cam Ranh|Xã Vạn Ninh|Xã Tu Bông|Xã Đại Lãnh|Xã Vạn Thắng|Xã Vạn Hưng|Phường Ninh Hòa|Xã Bắc Ninh Hòa|Xã Tây Ninh Hòa|Xã Hòa Trí|Phường Đông Ninh Hòa|Xã Tân Định|Phường Hòa Thắng|Xã Nam Ninh Hòa|Xã Khánh Vĩnh|Xã Trung Khánh Vĩnh|Xã Bắc Khánh Vĩnh|Xã Tây Khánh Vĩnh|Xã Nam Khánh Vĩnh|Xã Diên Khánh|Xã Diên Điền|Xã Diên Lâm|Xã Diên Thọ|Xã Diên Lạc|Xã Suối Hiệp|Xã Suối Dầu|Xã Khánh Sơn|Xã Tây Khánh Sơn|Xã Đông Khánh Sơn|Đặc khu Trường Sa|Phường Đô Vinh|Phường Bảo An|Phường Phan Rang|Phường Đông Hải|Xã Bác Ái Tây|Xã Bác Ái|Xã Bác Ái Đông|Xã Ninh Sơn|Xã Lâm Sơn|Xã Mỹ Sơn|Xã Anh Dũng|Phường Ninh Chử|Xã Công Hải|Xã Vĩnh Hải|Xã Thuận Bắc|Xã Ninh Hải|Xã Xuân Hải|Xã Ninh Phước|Xã Phước Hậu|Xã Phước Dinh|Xã Phước Hữu|Xã Thuận Nam|Xã Phước Hà|Xã Cà Ná
Đắk Lắk	Phường Tuy Hòa|Phường Bình Kiến|Phường Sông Cầu|Xã Xuân Lộc|Xã Xuân Cảnh|Xã Xuân Thọ|Phường Xuân Đài|Xã Đồng Xuân|Xã Xuân Lãnh|Xã Phú Mỡ|Xã Xuân Phước|Xã Tuy An Bắc|Xã Tuy An Đông|Xã Tuy An Tây|Xã Ô Loan|Xã Tuy An Nam|Xã Sơn Hòa|Xã Tây Sơn|Xã Vân Hòa|Xã Suối Trai|Xã Sông Hinh|Xã Đức Bình|Xã Ea Bá|Xã Ea Ly|Phường Phú Yên|Xã Sơn Thành|Xã Tây Hòa|Phường Đông Hòa|Phường Hòa Hiệp|Xã Hòa Thịnh|Xã Hòa Mỹ|Xã Hòa Xuân|Xã Phú Hòa 2|Xã Phú Hòa 1|Phường Tân Lập|Phường Buôn Ma Thuột|Phường Thành Nhất|Phường Tân An|Phường Ea Kao|Xã Hòa Phú|Xã Ea Drăng|Xã Ea H’Leo|Xã Ea Hiao|Xã Ea Wy|Xã Ea Khăl|Xã Ea Súp|Xã Ia Lốp|Xã Ea Rốk|Xã Ia Rvê|Xã Ea Bung|Xã Buôn Đôn|Xã Ea Wer|Xã Ea Nuôl|Xã Quảng Phú|Xã Ea Kiết|Xã Ea Tul|Xã Cư M’gar|Xã Ea M’Droh|Xã Cuôr Đăng|Phường Buôn Hồ|Xã Krông Búk|Xã Cư Pơng|Xã Pơng Drang|Xã Ea Drông|Phường Cư Bao|Xã Krông Năng|Xã Dliê Ya|Xã Tam Giang|Xã Phú Xuân|Xã Ea Kar|Xã Ea Knốp|Xã Ea Păl|Xã Ea Ô|Xã Cư Yang|Xã M’Drắk|Xã Cư Prao|Xã Ea Riêng|Xã Cư M’ta|Xã Krông Á|Xã Ea Trang|Xã Krông Bông|Xã Dang Kang|Xã Hòa Sơn|Xã Cư Pui|Xã Yang Mao|Xã Krông Pắc|Xã Ea Kly|Xã Ea Phê|Xã Ea Knuếc|Xã Tân Tiến|Xã Vụ Bổn|Xã Krông Ana|Xã Ea Ning|Xã Ea Ktur|Xã Ea Na|Xã Dray Bhăng|Xã Dur Kmăl|Xã Liên Sơn Lắk|Xã Đắk Liêng|Xã Đắk Phơi|Xã Krông Nô|Xã Nam Ka
Lâm Đồng	Phường Mũi Né|Phường Phú Thuỷ|Phường Hàm Thắng|Phường Phan Thiết|Phường Tiến Thành|Phường Bình Thuận|Xã Tuyên Quang|Xã Liên Hương|Xã Phan Rí Cửa|Xã Tuy Phong|Xã Vĩnh Hảo|Xã Bắc Bình|Xã Phan Sơn|Xã Hải Ninh|Xã Sông Lũy|Xã Lương Sơn|Xã Hồng Thái|Xã Hòa Thắng|Xã Hàm Thuận|Xã La Dạ|Xã Đông Giang|Xã Hồng Sơn|Xã Hàm Thuận Bắc|Xã Hàm Liêm|Xã Hàm Thuận Nam|Xã Hàm Thạnh|Xã Hàm Kiệm|Xã Tân Lập|Xã Tân Thành|Xã Tánh Linh|Xã Bắc Ruộng|Xã Nghị Đức|Xã Đồng Kho|Xã Suối Kiết|Xã Đức Linh|Xã Hoài Đức|Xã Nam Thành|Xã Trà Tân|Xã Tân Minh|Phường Phước Hội|Phường La Gi|Xã Hàm Tân|Xã Tân Hải|Xã Sơn Mỹ|Đặc khu Phú Quý|Phường Bắc Gia Nghĩa|Phường Nam Gia Nghĩa|Xã Quảng Sơn|Phường Đông Gia Nghĩa|Xã Quảng Hòa|Xã Quảng Khê|Xã Tà Đùng|Xã Cư Jút|Xã Đắk Wil|Xã Nam Dong|Xã Đức Lập|Xã Đắk Mil|Xã Đắk Sắk|Xã Thuận An|Xã Krông Nô|Xã Nam Đà|Xã Nâm Nung|Xã Quảng Phú|Xã Đức An|Xã Đắk Song|Xã Thuận Hạnh|Xã Trường Xuân|Xã Kiến Đức|Xã Quảng Trực|Xã Tuy Đức|Xã Quảng Tân|Xã Nhân Cơ|Xã Quảng Tín|Phường Lâm Viên - Đà Lạt|Phường Xuân Hương - Đà Lạt|Phường Cam Ly - Đà Lạt|Phường Xuân Trường - Đà Lạt|Phường 2 Bảo Lộc|Phường 1 Bảo Lộc|Phường B’Lao|Phường 3 Bảo Lộc|Phường Lang Biang - Đà Lạt|Xã Lạc Dương|Xã Đam Rông 4|Xã Nam Ban Lâm Hà|Xã Đinh Văn Lâm Hà|Xã Đam Rông 3|Xã Đam Rông 2|Xã Nam Hà Lâm Hà|Xã Đam Rông 1|Xã Phú Sơn Lâm Hà|Xã Phúc Thọ Lâm Hà|Xã Tân Hà Lâm Hà|Xã Đơn Dương|Xã D’Ran|Xã Ka Đô|Xã Quảng Lập|Xã Đức Trọng|Xã Hiệp Thạnh|Xã Tân Hội|Xã Ninh Gia|Xã Tà Năng|Xã Tà Hine|Xã Di Linh|Xã Đinh Trang Thượng|Xã Gia Hiệp|Xã Bảo Thuận|Xã Hòa Ninh|Xã Hòa Bắc|Xã Sơn Điền|Xã Bảo Lâm 1|Xã Bảo Lâm 5|Xã Bảo Lâm 4|Xã Bảo Lâm 2|Xã Bảo Lâm 3|Xã Đạ Huoai|Xã Đạ Huoai 2|Xã Đạ Huoai 3|Xã Đạ Tẻh|Xã Đạ Tẻh 3|Xã Đạ Tẻh 2|Xã Cát Tiên|Xã Cát Tiên 3|Xã Cát Tiên 2
Đồng Nai	Phường Bình Phước|Phường Đồng Xoài|Phường Phước Long|Phường Phước Bình|Xã Bù Gia Mập|Xã Đăk Ơ|Xã Đa Kia|Xã Bình Tân|Xã Phú Riềng|Xã Long Hà|Xã Phú Trung|Xã Phú Nghĩa|Xã Lộc Ninh|Xã Lộc Tấn|Xã Lộc Thạnh|Xã Lộc Quang|Xã Lộc Thành|Xã Lộc Hưng|Xã Thiện Hưng|Xã Hưng Phước|Xã Tân Tiến|Phường Bình Long|Phường An Lộc|Xã Tân Hưng|Xã Minh Đức|Xã Tân Quan|Xã Tân Khai|Xã Đồng Phú|Xã Tân Lợi|Xã Thuận Lợi|Xã Đồng Tâm|Xã Bù Đăng|Xã Đak Nhau|Xã Thọ Sơn|Xã Bom Bo|Xã Nghĩa Trung|Xã Phước Sơn|Phường Chơn Thành|Phường Minh Hưng|Xã Nha Bích|Phường Trảng Dài|Phường Hố Nai|Phường Tam Hiệp|Phường Long Bình|Phường Trấn Biên|Phường Biên Hòa|Phường Long Khánh|Phường Bình Lộc|Phường Bảo Vinh|Phường Xuân Lập|Phường Hàng Gòn|Xã Tân Phú|Xã Đak Lua|Xã Nam Cát Tiên|Xã Tà Lài|Xã Phú Lâm|Xã Trị An|Xã Phú Lý|Xã Tân An|Phường Tân Triều|Xã Định Quán|Xã Thanh Sơn|Xã Phú Vinh|Xã Phú Hòa|Xã La Ngà|Xã Trảng Bom|Xã Bàu Hàm|Xã Bình Minh|Xã Hưng Thịnh|Xã An Viễn|Xã Thống Nhất|Xã Gia Kiệm|Xã Dầu Giây|Xã Xuân Quế|Xã Cẩm Mỹ|Xã Xuân Đường|Xã Xuân Đông|Xã Sông Ray|Xã Long Thành|Phường Tam Phước|Phường Phước Tân|Phường Long Hưng|Xã An Phước|Xã Bình An|Xã Long Phước|Xã Phước Thái|Xã Xuân Lộc|Xã Xuân Bắc|Xã Xuân Thành|Xã Xuân Hòa|Xã Xuân Phú|Xã Xuân Định|Xã Nhơn Trạch|Xã Đại Phước|Xã Phước An
Hồ Chí Minh	Phường Thủ Dầu Một|Phường Phú Lợi|Phường Bình Dương|Phường Phú An|Phường Chánh Hiệp|Xã Dầu Tiếng|Xã Minh Thạnh|Xã Long Hòa|Xã Thanh An|Phường Bến Cát|Xã Trừ Văn Thố|Xã Bàu Bàng|Phường Chánh Phú Hòa|Phường Long Nguyên|Phường Tây Nam|Phường Thới Hòa|Phường Hòa Lợi|Xã Phú Giáo|Xã Phước Thành|Xã An Long|Xã Phước Hòa|Phường Tân Uyên|Phường Tân Khánh|Xã Bắc Tân Uyên|Xã Thường Tân|Phường Vĩnh Tân|Phường Bình Cơ|Phường Tân Hiệp|Phường Dĩ An|Phường Tân Đông Hiệp|Phường Đông Hòa|Phường Lái Thiêu|Phường Thuận Giao|Phường An Phú|Phường Thuận An|Phường Bình Hòa|Phường Vũng Tàu|Phường Tam Thắng|Phường Rạch Dừa|Phường Phước Thắng|Xã Long Sơn|Phường Bà Rịa|Phường Long Hương|Phường Tam Long|Xã Ngãi Giao|Xã Xuân Sơn|Xã Bình Giã|Xã Châu Đức|Xã Kim Long|Xã Nghĩa Thành|Xã Hồ Tràm|Xã Xuyên Mộc|Xã Bàu Lâm|Xã Hòa Hội|Xã Hòa Hiệp|Xã Bình Châu|Xã Long Điền|Xã Long Hải|Xã Đất Đỏ|Xã Phước Hải|Phường Phú Mỹ|Phường Tân Hải|Phường Tân Phước|Phường Tân Thành|Xã Châu Pha|Đặc khu Côn Đảo|Phường Tân Định|Phường Sài Gòn|Phường Bến Thành|Phường Cầu Ông Lãnh|Phường An Phú Đông|Phường Thới An|Phường Tân Thới Hiệp|Phường Trung Mỹ Tây|Phường Đông Hưng Thuận|Phường Linh Xuân|Phường Tam Bình|Phường Hiệp Bình|Phường Thủ Đức|Phường Long Bình|Phường Tăng Nhơn Phú|Phường Phước Long|Phường Long Phước|Phường Long Trường|Phường An Nhơn|Phường An Hội Đông|Phường An Hội Tây|Phường Gò Vấp|Phường Hạnh Thông|Phường Thông Tây Hội|Phường Bình Lợi Trung|Phường Bình Quới|Phường Bình Thạnh|Phường Gia Định|Phường Thạnh Mỹ Tây|Phường Tân Sơn Nhất|Phường Tân Sơn Hòa|Phường Bảy Hiền|Phường Tân Hòa|Phường Tân Bình|Phường Tân Sơn|Phường Tây Thạnh|Phường Tân Sơn Nhì|Phường Phú Thọ Hòa|Phường Phú Thạnh|Phường Tân Phú|Phường Đức Nhuận|Phường Cầu Kiệu|Phường Phú Nhuận|Phường An Khánh|Phường Bình Trưng|Phường Cát Lái|Phường Xuân Hòa|Phường Nhiêu Lộc|Phường Bàn Cờ|Phường Hòa Hưng|Phường Diên Hồng|Phường Vườn Lài|Phường Hòa Bình|Phường Phú Thọ|Phường Bình Thới|Phường Minh Phụng|Phường Xóm Chiếu|Phường Khánh Hội|Phường Vĩnh Hội|Phường Chợ Quán|Phường An Đông|Phường Chợ Lớn|Phường Phú Lâm|Phường Bình Phú|Phường Bình Tây|Phường Bình Tiên|Phường Chánh Hưng|Phường Bình Đông|Phường Phú Định|Phường Bình Hưng Hòa|Phường Bình Tân|Phường Bình Trị Đông|Phường Tân Tạo|Phường An Lạc|Phường Tân Hưng|Phường Tân Thuận|Phường Phú Thuận|Phường Tân Mỹ|Xã Tân An Hội|Xã An Nhơn Tây|Xã Nhuận Đức|Xã Thái Mỹ|Xã Phú Hòa Đông|Xã Bình Mỹ|Xã Củ Chi|Xã Hóc Môn|Xã Đông Thạnh|Xã Xuân Thới Sơn|Xã Bà Điểm|Xã Tân Nhựt|Xã Vĩnh Lộc|Xã Tân Vĩnh Lộc|Xã Bình Lợi|Xã Bình Hưng|Xã Hưng Long|Xã Bình Chánh|Xã Nhà Bè|Xã Hiệp Phước|Xã Cần Giờ|Xã Bình Khánh|Xã An Thới Đông|Xã Thạnh An
Tây Ninh	Phường Tân Ninh|Phường Bình Minh|Xã Tân Biên|Xã Tân Lập|Xã Thạnh Bình|Xã Trà Vong|Xã Tân Châu|Xã Tân Đông|Xã Tân Hội|Xã Tân Hòa|Xã Tân Thành|Xã Tân Phú|Xã Dương Minh Châu|Phường Ninh Thạnh|Xã Cầu Khởi|Xã Lộc Ninh|Xã Châu Thành|Xã Hảo Đước|Xã Phước Vinh|Xã Hòa Hội|Xã Ninh Điền|Phường Long Hoa|Phường Thanh Điền|Phường Hòa Thành|Phường Gò Dầu|Xã Thạnh Đức|Xã Phước Thạnh|Xã Truông Mít|Phường Gia Lộc|Xã Bến Cầu|Xã Long Chữ|Xã Long Thuận|Phường Trảng Bàng|Xã Hưng Thuận|Xã Phước Chỉ|Phường An Tịnh|Phường Long An|Phường Tân An|Phường Khánh Hậu|Xã Tân Hưng|Xã Hưng Điền|Xã Vĩnh Thạnh|Xã Vĩnh Châu|Xã Vĩnh Hưng|Xã Khánh Hưng|Xã Tuyên Bình|Phường Kiến Tường|Xã Bình Hiệp|Xã Bình Hòa|Xã Tuyên Thạnh|Xã Mộc Hóa|Xã Tân Thạnh|Xã Nhơn Hòa Lập|Xã Hậu Thạnh|Xã Nhơn Ninh|Xã Thạnh Hóa|Xã Bình Thành|Xã Thạnh Phước|Xã Tân Tây|Xã Đông Thành|Xã Mỹ Quý|Xã Đức Huệ|Xã Hậu Nghĩa|Xã Đức Hòa|Xã An Ninh|Xã Hiệp Hòa|Xã Đức Lập|Xã Mỹ Hạnh|Xã Hòa Khánh|Xã Bến Lức|Xã Thạnh Lợi|Xã Lương Hòa|Xã Bình Đức|Xã Mỹ Yên|Xã Thủ Thừa|Xã Mỹ Thạnh|Xã Mỹ An|Xã Tân Long|Xã Tân Trụ|Xã Nhựt Tảo|Xã Vàm Cỏ|Xã Cần Đước|Xã Rạch Kiến|Xã Long Cang|Xã Mỹ Lệ|Xã Tân Lân|Xã Long Hựu|Xã Cần Giuộc|Xã Phước Lý|Xã Mỹ Lộc|Xã Phước Vĩnh Tây|Xã Tân Tập|Xã Tầm Vu|Xã Vĩnh Công|Xã Thuận Mỹ|Xã An Lục Long
Đồng Tháp	Phường Đạo Thạnh|Phường Mỹ Tho|Phường Thới Sơn|Phường Mỹ Phong|Phường Trung An|Phường Long Thuận|Phường Gò Công|Phường Bình Xuân|Xã Tân Phước 1|Xã Tân Phước 2|Xã Hưng Thạnh|Xã Tân Phước 3|Xã Cái Bè|Xã Hậu Mỹ|Xã Mỹ Thiện|Xã Hội Cư|Xã Mỹ Đức Tây|Xã Mỹ Lợi|Xã Thanh Hưng|Xã An Hữu|Phường Mỹ Phước Tây|Phường Thanh Hòa|Phường Cai Lậy|Xã Thạnh Phú|Xã Mỹ Thành|Xã Tân Phú|Xã Bình Phú|Phường Nhị Quý|Xã Hiệp Đức|Xã Long Tiên|Xã Ngũ Hiệp|Xã Châu Thành|Xã Tân Hương|Xã Long Hưng|Xã Long Định|Xã Bình Trưng|Xã Vĩnh Kim|Xã Kim Sơn|Xã Chợ Gạo|Xã Mỹ Tịnh An|Xã Lương Hòa Lạc|Xã Tân Thuận Bình|Xã An Thạnh Thủy|Xã Bình Ninh|Xã Vĩnh Bình|Xã Đồng Sơn|Xã Phú Thành|Xã Vĩnh Hựu|Xã Long Bình|Xã Tân Thới|Xã Tân Phú Đông|Xã Tân Hòa|Xã Gia Thuận|Xã Tân Đông|Phường Sơn Qui|Xã Tân Điền|Xã Gò Công Đông|Phường Cao Lãnh|Phường Mỹ Ngãi|Phường Mỹ Trà|Phường Sa Đéc|Xã Tân Hồng|Xã Tân Hộ Cơ|Xã Tân Thành|Xã An Phước|Phường An Bình|Phường Hồng Ngự|Xã Thường Phước|Phường Thường Lạc|Xã Long Khánh|Xã Long Phú Thuận|Xã Tràm Chim|Xã Tam Nông|Xã An Hòa|Xã Phú Cường|Xã An Long|Xã Phú Thọ|Xã Tháp Mười|Xã Phương Thịnh|Xã Trường Xuân|Xã Mỹ Quí|Xã Đốc Binh Kiều|Xã Thanh Mỹ|Xã Mỹ Thọ|Xã Ba Sao|Xã Phong Mỹ|Xã Mỹ Hiệp|Xã Bình Hàng Trung|Xã Thanh Bình|Xã Tân Long|Xã Tân Thạnh|Xã Bình Thành|Xã Lấp Vò|Xã Mỹ An Hưng|Xã Tân Khánh Trung|Xã Hòa Long|Xã Tân Dương|Xã Lai Vung|Xã Phong Hòa|Xã Phú Hựu|Xã Tân Nhuận Đông|Xã Tân Phú Trung
Vĩnh Long	Phường Phú Khương|Phường An Hội|Phường Sơn Đông|Phường Bến Tre|Xã Giao Long|Xã Phú Túc|Xã Tân Phú|Phường Phú Tân|Xã Tiên Thủy|Xã Chợ Lách|Xã Phú Phụng|Xã Vĩnh Thành|Xã Hưng Khánh Trung|Xã Mỏ Cày|Xã Phước Mỹ Trung|Xã Tân Thành Bình|Xã Đồng Khởi|Xã Nhuận Phú Tân|Xã An Định|Xã Thành Thới|Xã Hương Mỹ|Xã Giồng Trôm|Xã Lương Hòa|Xã Lương Phú|Xã Châu Hòa|Xã Phước Long|Xã Tân Hào|Xã Hưng Nhượng|Xã Bình Đại|Xã Phú Thuận|Xã Lộc Thuận|Xã Châu Hưng|Xã Thạnh Trị|Xã Thạnh Phước|Xã Thới Thuận|Xã Ba Tri|Xã Mỹ Chánh Hòa|Xã Bảo Thạnh|Xã Tân Xuân|Xã An Ngãi Trung|Xã An Hiệp|Xã Tân Thủy|Xã Thạnh Phú|Xã Quới Điền|Xã Đại Điền|Xã Thạnh Hải|Xã An Qui|Xã Thạnh Phong|Phường Trà Vinh|Phường Nguyệt Hóa|Phường Long Đức|Xã Càng Long|Xã An Trường|Xã Tân An|Xã Bình Phú|Xã Nhị Long|Xã Cầu Kè|Xã An Phú Tân|Xã Phong Thạnh|Xã Tam Ngãi|Xã Tiểu Cần|Xã Hùng Hòa|Xã Tập Ngãi|Xã Tân Hòa|Xã Châu Thành|Xã Song Lộc|Phường Hòa Thuận|Xã Hưng Mỹ|Xã Hòa Minh|Xã Long Hòa|Xã Cầu Ngang|Xã Mỹ Long|Xã Vinh Kim|Xã Nhị Trường|Xã Hiệp Mỹ|Xã Trà Cú|Xã Tập Sơn|Xã Lưu Nghiệp Anh|Xã Hàm Giang|Xã Đại An|Xã Đôn Châu|Xã Long Hiệp|Phường Duyên Hải|Xã Long Thành|Phường Trường Long Hòa|Xã Long Hữu|Xã Ngũ Lạc|Xã Long Vĩnh|Xã Đông Hải|Phường Long Châu|Phường Phước Hậu|Phường Tân Ngãi|Xã An Bình|Phường Thanh Đức|Phường Tân Hạnh|Xã Long Hồ|Xã Phú Quới|Xã Nhơn Phú|Xã Bình Phước|Xã Cái Nhum|Xã Tân Long Hội|Xã Trung Thành|Xã Quới An|Xã Quới Thiện|Xã Trung Hiệp|Xã Trung Ngãi|Xã Hiếu Phụng|Xã Hiếu Thành|Xã Tam Bình|Xã Cái Ngang|Xã Hòa Hiệp|Xã Song Phú|Xã Ngãi Tứ|Phường Cái Vồn|Phường Bình Minh|Xã Tân Lược|Xã Mỹ Thuận|Xã Tân Quới|Phường Đông Thành|Xã Trà Ôn|Xã Hòa Bình|Xã Trà Côn|Xã Vĩnh Xuân|Xã Lục Sĩ Thành
An Giang	Phường Bình Đức|Phường Mỹ Thới|Phường Long Xuyên|Xã Mỹ Hòa Hưng|Phường Châu Đốc|Phường Vĩnh Tế|Xã An Phú|Xã Khánh Bình|Xã Nhơn Hội|Xã Phú Hữu|Xã Vĩnh Hậu|Phường Tân Châu|Phường Long Phú|Xã Vĩnh Xương|Xã Tân An|Xã Châu Phong|Xã Phú Tân|Xã Chợ Vàm|Xã Phú Lâm|Xã Hòa Lạc|Xã Phú An|Xã Bình Thạnh Đông|Xã Châu Phú|Xã Mỹ Đức|Xã Vĩnh Thạnh Trung|Xã Thạnh Mỹ Tây|Xã Bình Mỹ|Phường Thới Sơn|Phường Chi Lăng|Phường Tịnh Biên|Xã An Cư|Xã Núi Cấm|Xã Tri Tôn|Xã Ba Chúc|Xã Vĩnh Gia|Xã Ô Lâm|Xã Cô Tô|Xã An Châu|Xã Cần Đăng|Xã Vĩnh An|Xã Bình Hòa|Xã Vĩnh Hanh|Xã Chợ Mới|Xã Long Điền|Xã Cù Lao Giêng|Xã Nhơn Mỹ|Xã Long Kiến|Xã Hội An|Xã Thoại Sơn|Xã Phú Hòa|Xã Óc Eo|Xã Tây Phú|Xã Vĩnh Trạch|Xã Định Mỹ|Phường Rạch Giá|Phường Vĩnh Thông|Phường Tô Châu|Phường Hà Tiên|Xã Tiên Hải|Xã Kiên Lương|Xã Hòa Điền|Xã Vĩnh Điều|Xã Giang Thành|Xã Sơn Hải|Xã Hòn Nghệ|Xã Hòn Đất|Xã Bình Sơn|Xã Bình Giang|Xã Sơn Kiên|Xã Mỹ Thuận|Xã Tân Hiệp|Xã Tân Hội|Xã Thạnh Đông|Xã Châu Thành|Xã Thạnh Lộc|Xã Bình An|Xã Giồng Riềng|Xã Thạnh Hưng|Xã Ngọc Chúc|Xã Hòa Hưng|Xã Long Thạnh|Xã Hòa Thuận|Xã Gò Quao|Xã Định Hòa|Xã Vĩnh Hòa Hưng|Xã Vĩnh Tuy|Xã An Biên|Xã Tây Yên|Xã Đông Thái|Xã Vĩnh Hòa|Xã An Minh|Xã Đông Hòa|Xã U Minh Thượng|Xã Tân Thạnh|Xã Đông Hưng|Xã Vân Khánh|Xã Vĩnh Phong|Xã Vĩnh Bình|Xã Vĩnh Thuận|Đặc khu Phú Quốc|Đặc khu Thổ Châu|Đặc khu Kiên Hải
Cần Thơ	Phường Cái Khế|Phường Ninh Kiều|Phường Tân An|Phường An Bình|Phường Ô Môn|Phường Thới Long|Phường Phước Thới|Phường Bình Thủy|Phường Thới An Đông|Phường Long Tuyền|Phường Cái Răng|Phường Hưng Phú|Phường Thốt Nốt|Phường Tân Lộc|Phường Trung Nhứt|Phường Thuận Hưng|Xã Thạnh An|Xã Vĩnh Thạnh|Xã Vĩnh Trinh|Xã Thạnh Quới|Xã Thạnh Phú|Xã Trung Hưng|Xã Thới Lai|Xã Cờ Đỏ|Xã Thới Hưng|Xã Đông Hiệp|Xã Đông Thuận|Xã Trường Thành|Xã Trường Xuân|Xã Phong Điền|Xã Trường Long|Xã Nhơn Ái|Phường Vị Thanh|Phường Vị Tân|Xã Hỏa Lựu|Phường Ngã Bảy|Xã Tân Hòa|Xã Trường Long Tây|Xã Thạnh Xuân|Xã Châu Thành|Xã Đông Phước|Xã Phú Hữu|Xã Hòa An|Xã Hiệp Hưng|Xã Tân Bình|Xã Thạnh Hòa|Phường Đại Thành|Xã Phụng Hiệp|Xã Phương Bình|Xã Tân Phước Hưng|Xã Vị Thủy|Xã Vĩnh Thuận Đông|Xã Vĩnh Tường|Xã Vị Thanh 1|Phường Long Mỹ|Phường Long Bình|Phường Long Phú 1|Xã Vĩnh Viễn|Xã Lương Tâm|Xã Xà Phiên|Phường Sóc Trăng|Phường Phú Lợi|Xã Kế Sách|Xã An Lạc Thôn|Xã Phong Nẫm|Xã Thới An Hội|Xã Nhơn Mỹ|Xã Đại Hải|Xã Mỹ Tú|Xã Phú Tâm|Xã Hồ Đắc Kiện|Xã Long Hưng|Xã Thuận Hòa|Xã Mỹ Hương|Xã An Ninh|Xã Mỹ Phước|Xã An Thạnh|Xã Cù Lao Dung|Xã Long Phú|Xã Đại Ngãi|Xã Trường Khánh|Xã Tân Thạnh|Xã Trần Đề|Xã Liêu Tú|Xã Lịch Hội Thượng|Phường Mỹ Xuyên|Xã Tài Văn|Xã Thạnh Thới An|Xã Nhu Gia|Xã Hòa Tú|Xã Ngọc Tố|Xã Gia Hòa|Phường Ngã Năm|Xã Tân Long|Phường Mỹ Quới|Xã Phú Lộc|Xã Lâm Tân|Xã Vĩnh Lợi|Phường Vĩnh Châu|Phường Khánh Hòa|Xã Vĩnh Hải|Phường Vĩnh Phước|Xã Lai Hòa
Cà Mau	Phường Bạc Liêu|Phường Vĩnh Trạch|Phường Hiệp Thành|Xã Hồng Dân|Xã Ninh Quới|Xã Vĩnh Lộc|Xã Ninh Thạnh Lợi|Xã Phước Long|Xã Vĩnh Phước|Xã Vĩnh Thanh|Xã Phong Hiệp|Xã Hòa Bình|Xã Châu Thới|Xã Vĩnh Lợi|Xã Hưng Hội|Xã Vĩnh Mỹ|Xã Vĩnh Hậu|Phường Giá Rai|Phường Láng Tròn|Xã Phong Thạnh|Xã Gành Hào|Xã Đông Hải|Xã Long Điền|Xã An Trạch|Xã Định Thành|Phường An Xuyên|Phường Lý Văn Lâm|Phường Tân Thành|Phường Hòa Thành|Xã Nguyễn Phích|Xã U Minh|Xã Khánh An|Xã Khánh Lâm|Xã Thới Bình|Xã Biển Bạch|Xã Trí Phải|Xã Tân Lộc|Xã Hồ Thị Kỷ|Xã Trần Văn Thời|Xã Sông Đốc|Xã Đá Bạc|Xã Khánh Bình|Xã Khánh Hưng|Xã Cái Nước|Xã Lương Thế Trân|Xã Tân Hưng|Xã Hưng Mỹ|Xã Đầm Dơi|Xã Tạ An Khương|Xã Trần Phán|Xã Tân Thuận|Xã Quách Phẩm|Xã Thanh Tùng|Xã Tân Tiến|Xã Năm Căn|Xã Đất Mới|Xã Tam Giang|Xã Cái Đôi Vàm|Xã Phú Mỹ|Xã Phú Tân|Xã Nguyễn Việt Khái|Xã Tân Ân|Xã Phan Ngọc Hiển|Xã Đất Mũi
    """

    _ACCENTLESS_PREFIX_KEYS = {
        "tinh", "phuong", "xa", "duong", "pho", "ngo", "hem", "ngach",
        "kiet", "so", "nha", "lo", "to", "thon", "ap", "xom", "ban",
        "khupho", "kp", "tdp", "cum", "quan", "huyen", "tran", "khu",
    }

    _PROVINCE_ALIASES = {
        "Hồ Chí Minh": [
            "HCM", "HCMc", "HCMC", "Ho Chi Minh",
            "TPHCM", "TP.HCM", "TP. HCM", "TP HCM", "H.CM", "H.C.M",
            "T. HCM", "T HCM", "TPHồ Chí Minh", "TP. Hồ Chí Minh",
            "TP Hồ Chí Minh", "Thành phố Hồ Chí Minh",
        ],
        "Hà Nội": ["HN", "Ha Noi", "TP. Hà Nội", "TP Hà Nội", "Thành phố Hà Nội"],
        "Hải Phòng": ["HP", "Hai Phong", "TP. Hải Phòng", "TP Hải Phòng",
                      "Thành phố Hải Phòng"],
        "Cần Thơ": ["CT", "Can Tho", "TP. Cần Thơ", "TP Cần Thơ",
                    "Thành phố Cần Thơ"],
        "Đà Nẵng": ["DN", "Da Nang", "TP. Đà Nẵng", "TP Đà Nẵng",
                    "Thành phố Đà Nẵng"],
        "Huế": ["Thành phố Huế", "TP. Huế", "TP Huế"],
    }

    # ------------------------------------------------------------ matching
    class _TrieIndex:
        """Exact dict + character trie with banded OSA DP (same idea as the
        original prototype, rebuilt at runtime from the grader's lists)."""

        def __init__(self, names, aliases=(), role=""):
            self.role = role
            seen = set()
            clean = []
            for name in names:
                name = (name or "").strip()
                if name and name not in seen:
                    seen.add(name)
                    clean.append(name)
            self.names = clean
            self.entries = []          # (output_name, key, acc, is_alias, variant_keys)
            self.entry_meta = []       # (name_stripped_cf, name_nospace_cf)
            meta_by_name = {}
            key_ids = {}
            list_keys = set()

            for name in clean:
                key = Solution._key(name)
                acc = Solution._acc(name)
                variants = Solution._iy_variants(name)
                vkeys = {Solution._key(v) for v in variants}
                if key:
                    vkeys.add(key)
                vkeys = {k for k in vkeys if k}
                idx = len(self.entries)
                self.entries.append((name, key, acc, False, tuple(sorted(vkeys))))
                meta = (name.strip().casefold(), "".join(name.split()).casefold())
                meta_by_name[name] = meta
                self.entry_meta.append(meta)
                for k in vkeys:
                    key_ids.setdefault(k, set()).add(idx)
                    list_keys.add(k)

            alias_keys = set()
            for target, alias in aliases:
                if target not in seen:
                    continue
                key = Solution._key(alias)
                if not key or key in list_keys or key in alias_keys:
                    continue
                aliases_variants = Solution._iy_variants(alias)
                vkeys = {Solution._key(v) for v in aliases_variants}
                vkeys.add(key)
                vkeys = {k for k in vkeys if k}
                if any(k in list_keys or k in alias_keys for k in vkeys):
                    continue
                idx = len(self.entries)
                self.entries.append((target, key, Solution._acc(alias), True, tuple(sorted(vkeys))))
                self.entry_meta.append(meta_by_name[target])
                for k in vkeys:
                    key_ids.setdefault(k, set()).add(idx)
                    alias_keys.add(k)

            self.key_ids = {k: tuple(v) for k, v in key_ids.items()}
            use_bigram = (
                len(self.key_ids) > 2000
                or (self.role == "street" and len(self.key_ids) > 200)
            )
            if use_bigram:
                self.root = None
            else:
                root = {}
                for key, idxs in self.key_ids.items():
                    node = root
                    for c in key:
                        node = node.setdefault(c, {})
                    node[None] = list(idxs)
                self.root = root

            self.initial_map = {}
            self.reverse_initial = {}
            if role in ("street", "province"):
                for i, entry in enumerate(self.entries):
                    if entry[3]:
                        continue
                    norm = Solution._normalize_for_initial(entry[0], role)
                    ini = Solution._initialism_of_name(norm)
                    if ini:
                        self.initial_map.setdefault(ini, []).append(i)
                    abbr = Solution._abbreviation_key(entry[0])
                    if abbr:
                        self.reverse_initial.setdefault(abbr, []).append(i)

            # For a large street list the pure trie banded DP is too slow on
            # unmatched strings.  A length-bucketed bigram count filter +
            # bit-parallel OSA verification is used for large lists and for
            # street lists >200 keys; small province/ward lists keep the trie.
            self._bg_keys = None
            if use_bigram:
                keys = list(self.key_ids)
                self._bg_keys = keys
                self._bg_lens = [len(k) for k in keys]
                self._bg_peqs = [Solution._make_peq(k) for k in keys]
                self._bg_by_len = {}
                self._bg_len_postings = {}
                for u, key in enumerate(keys):
                    ln = len(key)
                    self._bg_by_len.setdefault(ln, []).append(u)
                    lpost = self._bg_len_postings.setdefault(ln, {})
                    padded = "#" + key + "$"
                    counts = {}
                    for i in range(len(padded) - 1):
                        g = padded[i:i + 2]
                        counts[g] = counts.get(g, 0) + 1
                    for g, c in counts.items():
                        lpost.setdefault(g, []).append((u, c))

        def exact(self, key):
            return self.key_ids.get(key, ())

        def _search_bigram(self, key, k, deadline=None):
            ids = self.key_ids.get(key)
            if ids:
                return [(i, 0) for i in ids]
            if k <= 0 or not key:
                return []
            b = len(key)
            counts = {}
            prev = "#"
            for c in key:
                g = prev + c
                counts[g] = counts.get(g, 0) + 1
                prev = c
            q_bigrams = list(counts.items())
            q_bigrams.append((prev + "$", 1))
            bg_keys = self._bg_keys
            bg_lens = self._bg_lens
            bg_peqs = self._bg_peqs
            bg_by_len = self._bg_by_len
            bg_len_postings = self._bg_len_postings
            key_ids = self.key_ids
            osa = Solution._osa_bitpar
            dist_cache = {}
            out = {}
            ops = 0
            timed_out = False

            for cur_k in range(1, k + 1):
                cands = []
                for n in range(max(1, b - cur_k), b + cur_k + 1):
                    need = (n if n > b else b) + 1 - 3 * cur_k
                    if need <= 0:
                        bucket = bg_by_len.get(n)
                        if bucket:
                            cands.extend(bucket)
                        continue
                    lpost = bg_len_postings.get(n)
                    if not lpost:
                        continue
                    # Rarest-first prefix filter: once rem_incl < need, no
                    # unseen candidate can possibly reach `need` shared bigrams.
                    ordered_q = sorted(
                        q_bigrams,
                        key=lambda item: len(lpost.get(item[0], ())),
                    )
                    rem_incl = b + 1
                    shared = {}
                    early_done = False
                    for g, qc in ordered_q:
                        post = lpost.get(g)
                        if rem_incl >= need:
                            if post:
                                for u, c in post:
                                    shared[u] = shared.get(u, 0) + (c if c < qc else qc)
                                    ops += 1
                                    if (deadline is not None and (ops & 511) == 0
                                            and time.perf_counter() >= deadline):
                                        timed_out = True
                                        break
                        else:
                            if not shared:
                                early_done = True
                                break
                            if len(shared) <= 64:
                                cands.extend(shared.keys())
                                early_done = True
                                break
                            if post:
                                for u, c in post:
                                    old = shared.get(u)
                                    if old is not None:
                                        shared[u] = old + (c if c < qc else qc)
                                        ops += 1
                                        if (deadline is not None and (ops & 511) == 0
                                                and time.perf_counter() >= deadline):
                                            timed_out = True
                                            break
                        rem_incl -= qc
                        if timed_out:
                            break
                    if not early_done:
                        for u, sh in shared.items():
                            if sh >= need:
                                cands.append(u)
                    if timed_out:
                        break
                for u in cands:
                    d = dist_cache.get(u)
                    if d is None:
                        if (deadline is not None and (ops & 63) == 0
                                and time.perf_counter() >= deadline):
                            timed_out = True
                            break
                        ops += 1
                        d = osa(bg_peqs[u], bg_lens[u], key)
                        dist_cache[u] = d
                    if d <= cur_k:
                        for idx in key_ids[bg_keys[u]]:
                            old = out.get(idx)
                            if old is None or d < old:
                                out[idx] = d
                if out or timed_out:
                    break
            return list(out.items())

        def search(self, key, k, deadline=None):
            """Return [(entry_index, distance)] with distance <= k."""
            ids = self.key_ids.get(key)
            if ids:
                return [(i, 0) for i in ids]
            if k <= 0 or not key:
                return []
            if self._bg_keys is not None:
                return self._search_bigram(key, k, deadline)

            n = len(key)
            kmax = k
            inf = kmax + 1
            first = [j if j <= kmax else inf for j in range(n + 1)]
            stack = [(child, ch, None, first, None, 1)
                     for ch, child in self.root.items() if ch is not None]
            out = {}
            checks = 0
            while stack:
                checks += 1
                if (deadline is not None and (checks & 1023) == 0
                        and time.perf_counter() >= deadline):
                    break
                node, ch, pch, prev, prev2, d = stack.pop()
                cur = [inf] * (n + 1)
                if d <= kmax:
                    cur[0] = d
                rowmin = cur[0]
                for j in range(max(1, d - kmax), min(n, d + kmax) + 1):
                    v = prev[j - 1] + (key[j - 1] != ch)
                    t = prev[j] + 1
                    if t < v:
                        v = t
                    t = cur[j - 1] + 1
                    if t < v:
                        v = t
                    if (pch is not None and j > 1
                            and ch == key[j - 2] and pch == key[j - 1]):
                        t = prev2[j - 2] + 1
                        if t < v:
                            v = t
                    cur[j] = v
                    if v < rowmin:
                        rowmin = v
                terminal = node.get(None)
                if terminal and cur[n] <= kmax:
                    dist = cur[n]
                    for idx in terminal:
                        old = out.get(idx)
                        if old is None or dist < old:
                            out[idx] = dist
                if rowmin <= kmax and d < n + kmax:
                    for c2, child in node.items():
                        if c2 is not None:
                            stack.append((child, c2, ch, cur, prev, d + 1))
            return list(out.items())

        def initial_match(self, text):
            ini = Solution._initialism_of_text(text)
            if not ini:
                return None
            ids = self.initial_map.get(ini)
            if ids and len(ids) == 1:
                return ids[0]
            return None

        def reverse_initial_match(self, text):
            """Input is a full name, list contains its abbreviation (LTK)."""
            words = [w for _, _, w in Solution._tokenize(text)
                     if any(c.isalpha() for c in w)]
            if len(words) < 2:
                return None
            ini = "".join(Solution._ascii_key(w)[0] for w in words)
            if not (2 <= len(ini) <= 5) or not ini.isalpha():
                return None
            ids = self.reverse_initial.get(ini)
            if ids and len(ids) == 1:
                return ids[0]
            return None

    class _Match:
        __slots__ = ("name", "dist", "removed", "chars", "is_alias",
                     "quality", "text")

        def __init__(self, name, dist, removed, chars, is_alias, quality, text):
            self.name = name
            self.dist = dist
            self.removed = removed
            self.chars = chars
            self.is_alias = is_alias
            self.quality = quality
            self.text = text

    # ------------------------------------------------------------ helpers
    @staticmethod
    @lru_cache(maxsize=65536)
    def _tokenize(text):
        toks = []
        for m in Solution._RE_ALNUM.finditer(text):
            w = m.group()
            s = m.start()
            e = m.end()
            if (len(w) == 1 or w[0].isdigit() or w.islower() or w.isupper()
                    or (w[0].isupper() and w[1:].islower())):
                toks.append((s, e, w))
            else:
                start = 0
                for j in range(1, len(w)):
                    if w[j].isupper() and w[j - 1].islower():
                        toks.append((s + start, s + j, w[start:j]))
                        start = j
                toks.append((s + start, e, w[start:]))
        return toks

    @staticmethod
    @lru_cache(maxsize=65536)
    def _ascii_key(tok):
        out = tok.lower().translate(Solution._VN_ASCII_TABLE)
        if out.isascii():
            return out
        return "".join(c for c in unicodedata.normalize("NFD", out)
                       if not unicodedata.combining(c))

    @staticmethod
    def _get_tone_fix():
        if Solution._TONE_FIX is None:
            d = {}
            for base, marks in (("a", "àáảãạ"), ("e", "èéẻẽẹ"), ("y", "ỳýỷỹỵ")):
                first = "u" if base == "y" else "o"
                first_marked = "ùúủũụ" if base == "y" else "òóỏõọ"
                for m, fm in zip(marks, first_marked):
                    d[first + m] = fm + base
            Solution._TONE_FIX = d
        return Solution._TONE_FIX

    @staticmethod
    def _accent_key(tok):
        tok = tok.lower()
        if len(tok) >= 2:
            fixed = Solution._get_tone_fix().get(tok[-2:])
            if fixed:
                return tok[:-2] + fixed
        return tok

    @staticmethod
    @lru_cache(maxsize=65536)
    def _key(text):
        return "".join(Solution._ascii_key(t)
                       for _, _, t in Solution._tokenize(text))

    @staticmethod
    @lru_cache(maxsize=65536)
    def _acc(text):
        return " ".join(Solution._accent_key(t)
                        for _, _, t in Solution._tokenize(text))

    @staticmethod
    def _accent_sim(a, b):
        if a == b:
            return 1.0
        if not a or not b:
            return 0.0
        return SequenceMatcher(None, a, b).ratio()

    @staticmethod
    def _make_peq(s):
        peq = {}
        for i, c in enumerate(s):
            peq[c] = peq.get(c, 0) | (1 << i)
        return peq

    @staticmethod
    def _osa_bitpar(peq, m, t):
        full = (1 << m) - 1
        vp, vn, d0, pm_old, dist, top = full, 0, 0, 0, m, 1 << (m - 1)
        for ch in t:
            pm = peq.get(ch, 0)
            tr = (((~d0) & pm) << 1) & pm_old
            d0 = ((((pm & vp) + vp) ^ vp) | pm | vn | tr) & full
            hp = (vn | ~(d0 | vp)) & full
            hn = d0 & vp
            if hp & top:
                dist += 1
            elif hn & top:
                dist -= 1
            hp = ((hp << 1) | 1) & full
            hn = (hn << 1) & full
            vp = (hn | ~(d0 | hp)) & full
            vn = hp & d0
            pm_old = pm
        return dist

    @staticmethod
    def _is_abbrev_input(text):
        toks = [t for _, _, t in Solution._tokenize(text)
                if any(c.isalpha() for c in t)]
        if not toks:
            return False
        if any(any(c.isdigit() for c in t) for t in toks):
            return False
        if not all(all(c.isupper() for c in t if c.isalpha()) for t in toks):
            return False
        if len(toks) == 1:
            return 2 <= len(toks[0]) <= 5
        return all(len(t) == 1 for t in toks) and 2 <= len(toks) <= 5

    @staticmethod
    def _role_prefix_bonus(text, role):
        toks = [t for _, _, t in Solution._tokenize(text)]
        if not toks:
            return 0.0
        first = toks[0]
        low = first.casefold()
        if role == "street":
            if any(c.isdigit() for c in first):
                return 2.0
            if low in {"đường", "phố", "ngõ", "hẻm", "ngách", "kiệt",
                       "đ", "ng", "h", "k", "số", "nhà", "lô", "tổ",
                       "thôn", "ấp", "xóm", "bản", "khu", "kp", "tdp", "cụm"}:
                return 2.0
        elif role == "ward":
            if low in {"phường", "xã", "thị", "trấn", "đặc",
                       "p", "x", "f", "tt"}:
                return 2.0
        elif role == "province":
            if (low in {"tỉnh", "thành", "tp", "t"}
                    or low.startswith(("tỉnh", "thànhphố", "tp"))):
                return 2.0
        return 0.0

    @staticmethod
    def _role_type_penalty(text, role, entry_name):
        """Use a full list label's type word to break ties.

        Example: input "XYên Hòa" (X = Xã) must prefer list "Xã Yên Hòa" over
        "Phường Yên Hòa".  Short list labels carry no type and are unaffected.
        """
        et = entry_name.casefold()
        if role == "ward":
            if et.startswith("phường "):
                entry_type = "phường"
            elif et.startswith("xã "):
                entry_type = "xã"
            elif et.startswith("thị trấn "):
                entry_type = "thị trấn"
            elif et.startswith("đặc khu "):
                entry_type = "đặc khu"
            else:
                return 0
        elif role == "province":
            if et.startswith("thành phố "):
                entry_type = "thành phố"
            elif et.startswith("tỉnh "):
                entry_type = "tỉnh"
            else:
                return 0
        else:
            return 0
        toks = [t for _, _, t in Solution._tokenize(text)]
        if not toks:
            return 0
        raw = toks[0]
        low = raw.casefold()
        if role == "ward":
            if (low in ("x", "xã") or low.startswith("xã")
                    or (len(raw) > 1 and raw[0] in "Xx" and raw[1].isupper())):
                input_type = "xã"
            elif (low in ("p", "phường", "f") or low.startswith("phường")
                    or (len(raw) > 1 and raw[0] in "PpFf" and raw[1].isupper())):
                input_type = "phường"
            elif (low in ("tt", "thị") or low.startswith("tt")
                    or low.startswith("thị")):
                input_type = "thị trấn"
            elif low == "đặc" or low.startswith("đặc"):
                input_type = "đặc khu"
            else:
                return 0
        else:
            if (low == "tp" or low.startswith("tp") or low.startswith("thành")):
                input_type = "thành phố"
            elif (low == "t" or low in ("tỉnh", "t.") or low.startswith("tỉnh")
                    or (len(raw) > 1 and raw[0] in "Tt" and raw[1].isupper())):
                input_type = "tỉnh"
            else:
                return 0
        return 0 if input_type == entry_type else 1

    @staticmethod
    def _prefix_mismatch(cand, entry_name, role):
        if role != "street":
            return 0
        ctoks = [t for _, _, t in Solution._tokenize(cand)]
        if len(ctoks) < 2:
            return 0
        first = ctoks[0].casefold()
        if first not in {"đường", "phố", "ngõ", "hẻm", "ngách", "kiệt",
                         "đ", "ng", "h", "k", "số"}:
            return 0
        etoks = [t for _, _, t in Solution._tokenize(entry_name)]
        if not etoks:
            return 0
        return 0 if etoks[0].casefold() == first else 1

    @staticmethod
    def _iy_variants(s):
        out = {s}
        for table in (Solution._Y_TO_I, Solution._I_TO_Y):
            words = []
            for w in s.split(" "):
                lw = w.lower()
                if (len(w) >= 2 and lw[-1] in table
                        and (lw[-2] in Solution._CONSONANTS
                             or lw[-3:-1] == "qu")
                        and w[:-1].isalpha()):
                    w = w[:-1] + table[lw[-1]]
                words.append(w)
            out.add(" ".join(words))
        return out

    @staticmethod
    def _max_dist(n):
        if n <= 3:
            return 0
        if n <= 8:
            return 1
        if n <= 13:
            return 2
        return 3

    @staticmethod
    def _initialism_of_name(name):
        words = [w for _, _, w in Solution._tokenize(name) if any(c.isalpha() for c in w)]
        if len(words) < 2:
            return None
        ini = "".join(Solution._ascii_key(w)[0] for w in words)
        return ini if 2 <= len(ini) <= 5 and ini.isalpha() else None

    @staticmethod
    def _initialism_of_text(text):
        words = [w for _, _, w in Solution._tokenize(text) if any(c.isalpha() for c in w)]
        if not words:
            return None
        if len(words) == 1:
            ini = Solution._ascii_key(words[0])
        else:
            ini = "".join(Solution._ascii_key(w)[0] for w in words)
        return ini if 2 <= len(ini) <= 5 and ini.isalpha() else None

    @staticmethod
    def _split_prefix(name, prefixes):
        """Return (matched_prefix, rest).  Separate words always match; a
        glued prefix only matches when the rest starts with an uppercase letter
        (or the prefix ends with a dot).  This avoids turning 'Tây Ninh' into
        'ây Ninh' while still handling 'PBình', 'TQuảng', 'TPHCM'."""
        for pref in sorted(prefixes, key=len, reverse=True):
            if not name.casefold().startswith(pref.casefold()):
                continue
            rest = name[len(pref):]
            if not rest:
                continue
            if rest[0].isspace():
                return pref, rest.lstrip()
            if pref.endswith(".") or rest[0].isupper():
                return pref, rest
        return "", name

    @staticmethod
    def _normalize_for_initial(name, role):
        prefixes = (Solution._STRIP_STREET if role == "street"
                    else Solution._STRIP_PROVINCE if role == "province"
                    else ())
        _, rest = Solution._split_prefix(name, prefixes)
        return rest

    @staticmethod
    def _abbreviation_key(name):
        """If the list value itself is an abbreviation (LTK, NKKN, T.T.H...),
        return its ascii key; otherwise None."""
        toks = [t for _, _, t in Solution._tokenize(name) if any(c.isalpha() for c in t)]
        if not toks:
            return None
        if any(any(c.isdigit() for c in t) for t in toks):
            return None
        if not all(all(c.isupper() for c in t if c.isalpha()) for t in toks):
            return None
        if len(toks) == 1:
            if not (2 <= len(toks[0]) <= 5):
                return None
        elif any(len(t) != 1 for t in toks):
            return None
        k = "".join(Solution._ascii_key(t) for t in toks)
        if not (2 <= len(k) <= 5) or not k.isalpha():
            return None
        return k

    @staticmethod
    def _province_variants(base, is_city):
        out = {base}
        if is_city:
            prefixes = ("Thành phố", "TP.", "TP", "Tp.", "Tp")
        else:
            prefixes = ("Tỉnh", "T.", "T")
        for p in prefixes:
            out.add(p + " " + base)
            out.add(p + base)
        return out

    @staticmethod
    def _ward_variants(base, prefix_type):
        table = {
            "phường": ("Phường", "P.", "P", "F.", "F"),
            "xã": ("Xã", "X.", "X"),
            "thị trấn": ("Thị trấn", "TT.", "TT"),
            "đặc khu": ("Đặc khu",),
        }
        out = {base}
        for p in table.get(prefix_type, ()):
            out.add(p + " " + base)
            out.add(p + base)
        return out

    @staticmethod
    def _street_variants(base, street_type):
        table = {
            "Đường": ("Đường",), "Phố": ("Phố",), "Ngõ": ("Ngõ",),
            "Hẻm": ("Hẻm",), "Ngách": ("Ngách",), "Kiệt": ("Kiệt",),
        }
        out = {base}
        for p in table.get(street_type, ()):
            out.add(p + " " + base)
            out.add(p + base)
        return out

    # ------------------------------------------------------------ init
    def __init__(self, list_province, list_ward, list_street):
        self.list_province = [x.strip() for x in list_province if x and x.strip()]
        self.list_ward = [x.strip() for x in list_ward if x and x.strip()]
        self.list_street = [x.strip() for x in list_street if x and x.strip()]
        self.list_province = list(dict.fromkeys(self.list_province))
        self.list_ward = list(dict.fromkeys(self.list_ward))
        self.list_street = list(dict.fromkeys(self.list_street))

        self._default = {"province": None, "ward": None, "street": None}
        self._deadline = None

        prov_aliases = self._make_aliases("province")
        ward_aliases = self._make_aliases("ward")
        street_aliases = self._make_aliases("street")

        self._index = {
            "province": self._TrieIndex(self.list_province, prov_aliases, "province"),
            "ward": self._TrieIndex(self.list_ward, ward_aliases, "ward"),
            "street": self._TrieIndex(self.list_street, street_aliases, "street"),
        }
        self._ward_to_province, self._admin_ward_label = self._build_admin_ward_maps()
        self._province_label_by_short = self._build_province_label_map()

    def _build_admin_ward_maps(self):
        """Build (cached) current-2025 ward -> province map."""
        if Solution._WARD_TO_PROVINCE_CACHE is None:
            prefixes_by_kind = {
                "phường": ("", "phuong", "p", "f"),
                "xã": ("", "xa", "x"),
                "thị trấn": ("", "thitran", "tt"),
                "đặc khu": ("", "dackhu"),
            }
            mapping = {}
            for line in self._ADMIN_WARDS.strip().splitlines():
                if not line.strip() or "\t" not in line:
                    continue
                prov, wards = line.split("\t", 1)
                prov = prov.strip()
                for full in wards.split("|"):
                    full = full.strip()
                    if not full:
                        continue
                    base = full
                    kind = "phường"
                    for prefix, k in (("Phường ", "phường"), ("Xã ", "xã"),
                                      ("Thị trấn ", "thị trấn"),
                                      ("Đặc khu ", "đặc khu")):
                        if full.startswith(prefix):
                            base = full[len(prefix):]
                            kind = k
                            break
                    base_key = self._key(base)
                    if not base_key:
                        continue
                    for pkey in prefixes_by_kind[kind]:
                        key = pkey + base_key
                        old = mapping.get(key)
                        if old is None:
                            if key not in mapping:
                                mapping[key] = prov
                        elif old != prov:
                            mapping[key] = None
            Solution._WARD_TO_PROVINCE_CACHE = {
                k: v for k, v in mapping.items() if v is not None
            }
        return Solution._WARD_TO_PROVINCE_CACHE, {}

    def _build_province_label_map(self):
        """Map current province shorts to the exact value present in list_province."""
        labels = set(self.list_province)
        out = {}
        index = self._index["province"]
        for short in self._PROVINCE_SHORTS:
            variants = set(self._province_variants(short, short in self._CITY_SHORTS))
            variants.add(short)
            for alias in self._PROVINCE_ALIASES.get(short, ()):
                variants.add(alias)
            for variant in variants:
                for idx in index.exact(self._key(variant)):
                    name = index.entries[idx][0]
                    if name in labels:
                        out[short] = name
                        break
                if short in out:
                    break
        return out

    def _infer_province_from_ward(self, out):
        if out.get("province") is not None or not out.get("ward"):
            return out
        short = self._ward_to_province.get(self._key(out["ward"]))
        if short:
            label = self._province_label_by_short.get(short)
            if label is not None:
                out["province"] = label
        return out

    def _make_aliases(self, role):
        specs = []

        if role == "province":
            forms = {}
            key_identity = {}

            def register(identity, base, is_city):
                variants = self._province_variants(base, is_city)
                forms.setdefault(identity, set()).update(variants)
                for variant in variants:
                    k = self._key(variant)
                    if k and k not in key_identity:
                        key_identity[k] = identity

            # Current 34 provinces/cities.  Generating the full/short/TP/T
            # variants for every identity lets the grader's list use any of
            # those spellings while the parser still returns the list value.
            for short in self._PROVINCE_SHORTS:
                register(short, short, short in self._CITY_SHORTS)
            for target, aliases in self._PROVINCE_ALIASES.items():
                is_city = target in self._CITY_SHORTS
                if target not in forms:
                    register(target, target, is_city)
                for alias in aliases:
                    # "ĐN"/"DN" are handled after we know which Đà Nẵng /
                    # Đồng Nai values are actually present.
                    if self._key(alias) == "dn":
                        continue
                    register(target, alias, is_city)
            resolved = []
            present = set()
            for name in self.list_province:
                whole_key = self._key(name)
                identity = key_identity.get(whole_key)
                prefix, base = self._split_prefix(name, self._STRIP_PROVINCE)
                if identity is None and base != name:
                    identity = key_identity.get(self._key(base))
                if identity is None:
                    identity = base if base else name
                resolved.append((name, identity, prefix, base))
                present.add(identity)

            # ĐN is ambiguous when both Đà Nẵng and Đồng Nai are present.
            if "Đà Nẵng" in present and "Đồng Nai" not in present:
                target = "Đà Nẵng"
                for alias in ("ĐN", "DN"):
                    forms.setdefault(target, set()).add(alias)
                    key_identity.setdefault(self._key(alias), target)
            elif "Đồng Nai" in present and "Đà Nẵng" not in present:
                target = "Đồng Nai"
                for alias in ("ĐN", "DN"):
                    forms.setdefault(target, set()).add(alias)
                    key_identity.setdefault(self._key(alias), target)

            for name, identity, prefix, base in resolved:
                is_city = identity in self._CITY_SHORTS
                if identity not in forms:
                    if prefix:
                        low = prefix.casefold()
                        if low in ("thành phố", "tp.", "tp", "tp"):
                            is_city = True
                        elif low in ("tỉnh", "t.", "t"):
                            is_city = False
                        variants = self._province_variants(base, is_city)
                        forms[identity] = set(variants)
                        for variant in variants:
                            key_identity.setdefault(self._key(variant), identity)
                    else:
                        forms[identity] = {identity}

                alias_set = set(forms.get(identity, ()))
                for alias in self._PROVINCE_ALIASES.get(identity, []):
                    if self._key(alias) != "dn":
                        alias_set.add(alias)
                if base != name and base:
                    base_identity = key_identity.get(self._key(base))
                    if base_identity and base_identity != identity:
                        alias_set.update(forms.get(base_identity, ()))
                for alias in alias_set:
                    if alias and alias != name:
                        specs.append((name, alias))
            return specs

        if role == "ward":
            for name in self.list_ward:
                prefix, base = self._split_prefix(name, self._STRIP_WARD)
                if not prefix:
                    continue
                low = prefix.casefold()
                if low in ("phường", "p.", "p", "f.", "f"):
                    prefix_type = "phường"
                elif low in ("xã", "x.", "x"):
                    prefix_type = "xã"
                elif low in ("thị trấn", "tt.", "tt"):
                    prefix_type = "thị trấn"
                else:
                    prefix_type = "đặc khu"
                for variant in self._ward_variants(base, prefix_type):
                    if variant and variant != name:
                        specs.append((name, variant))
            return specs

        for name in self.list_street:
            prefix, base = self._split_prefix(name, self._STRIP_STREET)
            if not prefix:
                continue
            for variant in self._street_variants(base, prefix):
                if variant and variant != name:
                    specs.append((name, variant))
        return specs

    # ------------------------------------------------------------ candidates
    def _token_removable(self, token, state, house, role=None):
        low = token.casefold()
        if role == "province":
            # "Thành" alone is usually the last word of a ward/street name
            # ("Bình Thành Lâm Đồng"), not a province label.  A real label is
            # the two-token "Thành phố".
            if low in ("thành", "thanh"):
                return (len(state) > 1
                        and self._ascii_key(state[1]) == "pho")
            if low == "tĩnh":
                return False
            return low in ("tỉnh", "tinh", "phố", "pho", "tp", "t")
        if low in self._REMOVABLE_TOKENS:
            return True
        ak = self._ascii_key(token)
        if ak in self._ACCENTLESS_PREFIX_KEYS:
            return True
        if len(state) > 1:
            nxt_ak = self._ascii_key(state[1])
            if ((ak == "thi" and nxt_ak == "tran")
                    or (ak == "thanh" and nxt_ak == "pho")
                    or (ak == "dac" and nxt_ak == "khu")):
                return True
        if any(c.isdigit() for c in token):
            return True
        if len(token) == 1 and token.isalpha():
            # A generated house-number letter is uppercase (T18, F1614, D2,
            # B5).  Lowercase one-letter tokens such as the "ỗ" left by a
            # deleted leading "Đ" must stay part of the street name.
            if not token.isupper():
                return False
            if house:
                return True
            if len(state) > 1:
                nxt = state[1]
                if (nxt.casefold() in self._REMOVABLE_TOKENS
                        or any(c.isdigit() for c in nxt)):
                    return True
        return False

    @staticmethod
    def _is_district_marker(toks, i):
        """True when toks[i] begins a district label.

        The graded vocabulary has no district list, but noisy input
        may still contain "Quận X", "Huyện X", "Thị xã X" or "Q./H. X".
        Those segments must be ignored instead of being matched as a ward or
        province.  This helper handles full words; Q./H. are considered
        separately as candidate splits because H. also means Hẻm.
        """
        if i < 0 or i >= len(toks):
            return False
        low = toks[i].casefold()
        if low in ("quận", "huyện", "tx"):
            return True
        return (low == "thị" and i + 1 < len(toks)
                and toks[i + 1].casefold() == "xã")

    @staticmethod
    def _is_city_marker(toks, i):
        """True for a 'Thành phố X' / 'TP. X' label position.

        Such a label can be the province itself, but in a noisy address it
        can also be a district-level city between ward and province.
        """
        if i < 0 or i >= len(toks):
            return False
        low = toks[i].casefold()
        if low in ("tp", "thànhphố"):
            return True
        return (low == "thành" and i + 1 < len(toks)
                and toks[i + 1].casefold() == "phố")

    @staticmethod
    def _is_abbrev_district_marker(toks, i):
        """Q./H. used for Quận/Huyện, e.g. 'P. 1 Q. 1 Tỉnh X'.

        Single-letter H is also Hẻm at the start of a street, so this is only
        a candidate split; the caller compares it with the normal parse.
        """
        if i < 0 or i + 1 >= len(toks):
            return False
        tok = toks[i]
        return len(tok) == 1 and tok in "QH"

    @staticmethod
    def _district_group_starts(toks, start=0, end=None):
        """Start indices of district labels, collapsing "Quận/Huyện X"."""
        end = len(toks) if end is None else end
        out = []
        for i in range(max(0, start), min(len(toks), end)):
            if not Solution._is_district_marker(toks, i):
                continue
            if i > 0 and Solution._is_district_marker(toks, i - 1):
                continue
            out.append(i)
        return out

    @staticmethod
    def _looks_district(text):
        toks = [t for _, _, t in Solution._tokenize(text)]
        return bool(toks) and Solution._is_district_marker(toks, 0)

    @staticmethod
    def _looks_city_admin(text):
        toks = [t for _, _, t in Solution._tokenize(text)]
        return bool(toks) and Solution._is_city_marker(toks, 0)

    def _candidates(self, text, role=None):
        toks = tuple(t for _, _, t in self._tokenize(text))
        if not toks:
            return []
        raw0 = text.strip()
        if not raw0.startswith(toks[0]):
            raw0 = " ".join(toks)
        origin_len = len(raw0)
        results = {}
        stack = [(toks, False, raw0)]
        seen = set()
        while stack:
            state, house, raw = stack.pop()
            skey = (state, house, raw)
            if skey in seen:
                continue
            seen.add(skey)
            if not state:
                continue
            cand = " ".join(state)
            removed_tokens = len(toks) - len(state)
            removed_chars = max(0, origin_len - len(raw))
            ckey = (cand, raw)
            if ckey not in results or (removed_tokens, removed_chars) < results[ckey]:
                results[ckey] = (removed_tokens, removed_chars)
            if len(seen) > 400:
                continue

            first = state[0]
            first_low = first.casefold()
            if self._token_removable(first, state, house, role):
                new_house = (house or any(c.isdigit() for c in first)
                             or (len(first) == 1 and first.isalpha()))
                if raw.startswith(first):
                    new_raw = raw[len(first):].lstrip(" \t,;/-")
                else:
                    new_raw = " ".join(state[1:])
                stack.append((state[1:], new_house, new_raw))

            if (first_low not in self._REMOVABLE_TOKENS
                    and not (first.isalpha() and first.isupper()
                             and len(first) <= 5)):
                pref_entries = self._CHAR_PREFIXES_BY_CH.get(first_low[0], ())
                first_len = len(first)
                for pref_cf, pref_len, is_short in pref_entries:
                    if first_len > pref_len and first_low.startswith(pref_cf):
                        remainder = first[pref_len:]
                        if not any(c.isalpha() for c in remainder):
                            continue
                        # Single-letter/short abbreviations are only cut when
                        # glued to an upper-case name: PBình, TQuảng, TpHCM.
                        if is_short and not remainder[0].isupper():
                            continue
                        new_state = (remainder,) + state[1:]
                        if raw.startswith(first):
                            new_raw = remainder + raw[first_len:]
                        else:
                            new_raw = " ".join(new_state)
                        stack.append((new_state, house, new_raw))
        return [(cand, meta[0], meta[1], raw)
                for (cand, raw), meta in results.items()]

    # ------------------------------------------------------------ matching a segment
    def _out_of_time(self):
        return (self._deadline is not None
                and time.perf_counter() >= self._deadline)

    def _match_segment(self, text, role, fuzzy_budget=None, use_fuzzy=True):
        # Never gate O(1) exact/repair/abbreviation lookups behind the deadline;
        # only fuzzy searches check self._out_of_time().
        if self._looks_district(text):
            return None
        # A province-level city label cannot be a ward either.
        if role == "ward" and self._looks_city_admin(text):
            return None
        if role == "province":
            # "Tĩnh" (tilde) is a common ward ending (Tuệ Tĩnh), not the
            # province label "Tỉnh" (hook).  The accent-insensitive aliases
            # would otherwise swallow it from the ward.
            first = next((t for _, _, t in self._tokenize(text)
                          if any(c.isalpha() for c in t)), "")
            if first.casefold() == "tĩnh":
                return None
        index = self._index[role]
        entry_meta = index.entry_meta
        cands = self._candidates(text, role)
        if not cands:
            return None
        ordered = sorted(cands, key=lambda x: (x[1], x[2], -len(x[0])))
        bonus = self._role_prefix_bonus(text, role)

        # 1) exact matches (distance 0), best candidate first.
        # `mismatch` stops the accent-insensitive key from turning the type
        # prefix "Đường" into the street surname "Dương":
        #   "74 Đường Lê Hoài" must prefer list "Lê Hoài" over "Dương Lê Hoài".
        best = None
        for cand, removed, chars, raw in cands:
            key = self._key(cand)
            if not key:
                continue
            ids = index.exact(key)
            if not ids:
                continue
            acc = self._acc(cand)
            raw_cf = raw.strip().casefold()
            raw_nospace = "".join(raw.split()).casefold()
            for idx in ids:
                entry = index.entries[idx]
                entry_cf, entry_nospace = entry_meta[idx]
                mismatch = self._prefix_mismatch(cand, entry[0], role)
                type_penalty = self._role_type_penalty(text, role, entry[0])
                raw_exact = 0 if raw_cf == entry_cf else 1
                raw_nospace_cmp = 0 if raw_nospace == entry_nospace else 1
                sim = self._accent_sim(acc, entry[2])
                sort_key = (0, mismatch, type_penalty, raw_exact, raw_nospace_cmp,
                            -sim, removed, chars, 0, 1 if entry[3] else 0,
                            -len(key), idx)
                if best is None or sort_key < best[0]:
                    best = (sort_key,
                            self._Match(entry[0], 0, removed, chars, entry[3],
                                        100.0 + bonus - 0.01 * removed, cand))

        # 1b) A teacher-generated typo is often exactly the removal of the
        # leading "Đ" of a name ("oàn Hoàng Minh", "C 10"...).
        # Skip when step 1 already found a perfect unstripped exact match.
        if (role in self._ROLES
                and not (best is not None
                         and best[0][:8] == (0, 0, 0, 0, 0, -1.0, 0, 0))):
            repair_skip = self._REPAIR_SKIP_FIRST
            repair_best = None
            for cand, removed, chars, raw in ordered:
                toks = self._tokenize(cand)
                if not toks:
                    continue
                first = toks[0][2]
                if first[0] in "Đđ":
                    continue
                if first.casefold() in repair_skip:
                    continue
                repaired = "Đ" + cand
                repair_raw = "Đ" + raw if raw else repaired
                key = self._key(repaired)
                ids = index.exact(key)
                if not ids:
                    continue
                acc = self._acc(repaired)
                rraw_cf = repair_raw.strip().casefold()
                rraw_nospace = "".join(repair_raw.split()).casefold()
                for idx in ids:
                    entry = index.entries[idx]
                    entry_cf, entry_nospace = entry_meta[idx]
                    mismatch = self._prefix_mismatch(repaired, entry[0], role)
                    type_penalty = self._role_type_penalty(text, role, entry[0])
                    raw_exact = 0 if rraw_cf == entry_cf else 1
                    raw_nospace_cmp = 0 if rraw_nospace == entry_nospace else 1
                    sim = self._accent_sim(acc, entry[2])
                    sort_key = (0, mismatch, type_penalty, raw_exact,
                                raw_nospace_cmp, -sim, removed, chars, 1,
                                1 if entry[3] else 0, -len(key), idx)
                    if repair_best is None or sort_key < repair_best[0]:
                        repair_best = (sort_key,
                                       self._Match(entry[0], 1, removed, chars,
                                                   entry[3], 99.0 + bonus, cand))
            if repair_best is not None and (best is None or repair_best[0] < best[0]):
                best = repair_best
        if best is not None:
            return best[1]

        # 2) High-confidence abbreviation fallback before fuzzy.  This keeps
        # "HVY" -> "Hà Vĩnh Yến" and "Lý Thường Kiệt" -> list "LTK" from being
        # drowned by a fuzzy match to an unrelated list entry.
        if role in ("street", "province"):
            for cand, removed, chars, raw in ordered:
                if self._is_abbrev_input(cand):
                    idx = index.initial_match(cand)
                    if idx is not None:
                        entry = index.entries[idx]
                        return self._Match(entry[0], 0, removed, chars,
                                           entry[3], 95.0 + bonus, cand)
            for cand, removed, chars, raw in ordered:
                if self._is_abbrev_input(cand):
                    continue
                idx = index.reverse_initial_match(cand)
                if idx is not None:
                    entry = index.entries[idx]
                    return self._Match(entry[0], 0, removed, chars,
                                       entry[3], 95.0 + bonus, cand)

        # 3) fuzzy search: length-bucketed bigram + bit-parallel OSA for large
        #    and >200-key street lists, character trie + banded OSA otherwise.
        #    Prioritize candidates whose leading house-number/prefix was stripped
        #    so the budget is spent on the actual name first.
        if use_fuzzy and not self._out_of_time():
            removable = self._REMOVABLE_TOKENS
            fuzzy_items = []
            for cand, removed, chars, raw in cands:
                first = cand.split(" ", 1)[0]
                noisy_lead = (
                    1 if (any(c.isdigit() for c in first)
                          or first.casefold() in removable)
                    else 0
                )
                fuzzy_items.append((noisy_lead, removed, chars, -len(cand), cand, raw))
            if len(fuzzy_items) > 1:
                fuzzy_items.sort()
            for noisy_lead, removed, chars, _neg_len, cand, raw in fuzzy_items:
                if (noisy_lead == 1 and role == "street"
                        and index._bg_keys is not None
                        and best is not None and best[0][0] <= 1):
                    break
                if self._out_of_time():
                    break
                key = self._key(cand)
                if not key:
                    continue
                k = self._max_dist(len(key))
                # Allow two edits on the street list; the per-address
                # street budget and length-bucketed bigram keep it bounded.
                if role == "street" and k > 2:
                    k = 2
                if k <= 0:
                    continue
                # Bound expensive street fuzzy searches per address.  Exact,
                # leading-Đ repair and initialism matching above are unaffected.
                if (role == "street" and index._bg_keys is not None
                        and fuzzy_budget is not None):
                    if fuzzy_budget[0] <= 0:
                        break
                    fuzzy_budget[0] -= 1
                res = index.search(key, k, self._deadline)
                if not res:
                    continue
                acc = self._acc(cand)
                for idx, dist in res:
                    entry = index.entries[idx]
                    mismatch = self._prefix_mismatch(cand, entry[0], role)
                    type_penalty = self._role_type_penalty(text, role, entry[0])
                    sim = self._accent_sim(acc, entry[2])
                    sort_key = (dist, mismatch, type_penalty, removed, chars,
                                1 if entry[3] else 0, -sim, -len(key), idx)
                    if best is None or sort_key < best[0]:
                        best = (sort_key,
                                self._Match(entry[0], dist, removed, chars, entry[3],
                                            90.0 + bonus - 10.0 * dist - 0.01 * removed, cand))
        if best is not None:
            return best[1]

        # 4) last-resort initialism fallback (e.g. a lowercase abbreviation).
        if role in ("street", "province"):
            for cand, removed, chars, raw in ordered:
                # Full multi-word names can share initials with another entry
                # ("Thành Huế" -> "Thanh Hóa").  Only single-token or
                # single-letter abbreviations belong in this last-resort path.
                ctoks = [t for _, _, t in self._tokenize(cand)
                         if any(c.isalpha() for c in t)]
                if not (len(ctoks) == 1
                        or (ctoks and all(len(t) == 1 for t in ctoks))):
                    continue
                idx = index.initial_match(cand)
                if idx is not None:
                    entry = index.entries[idx]
                    return self._Match(entry[0], 0, removed, chars, entry[3], 40.0 + bonus, cand)
            for cand, removed, chars, raw in ordered:
                idx = index.reverse_initial_match(cand)
                if idx is not None:
                    entry = index.entries[idx]
                    return self._Match(entry[0], 0, removed, chars, entry[3], 40.0 + bonus, cand)
        return None

    # ------------------------------------------------------------ segmentation
    @staticmethod
    def _split_segments(text):
        if "," not in text and ";" not in text:
            s = text.strip()
            return [s] if s else []
        parts = [p.strip() for p in Solution._RE_SPLIT.split(text)]
        return [p for p in parts if p]

    def _marker_triples(self, text):
        """Split a comma-less address using type keywords (Xã/Phường/Tỉnh/...).

        Only used as a fallback when the normal comma segmentation is missing
        or incomplete; addresses with the usual three comma-separated parts
        never take this path.
        """
        raw_toks = self._tokenize(text)
        toks = [t for _, _, t in raw_toks]
        if not toks:
            return []
        district_starts = self._district_group_starts(toks)
        city_starts = [i for i in range(len(toks))
                       if self._is_city_marker(toks, i)]
        ward_markers = []
        prov_markers = []
        for i, tok in enumerate(toks):
            low = tok.casefold()
            nxt = toks[i + 1].casefold() if i + 1 < len(toks) else ""
            if low in ("phường", "xã", "p", "x", "f", "tt"):
                ward_markers.append(i)
                continue
            if low == "thị" and nxt == "trấn":
                ward_markers.append(i)
                continue
            if low == "đặc" and nxt == "khu":
                ward_markers.append(i)
                continue
            if low == "tỉnh":
                prov_markers.append(i)
                continue
            if low == "thành" and nxt == "phố":
                prov_markers.append(i)
                continue
            if low in ("tp", "t"):
                prov_markers.append(i)
                continue
            if low.startswith(("phường", "xã", "thịtrấn", "đặckhu")):
                ward_markers.append(i)
                continue
            if low.startswith(("tỉnh", "thànhphố", "tp")) and len(low) > 2:
                prov_markers.append(i)
                continue
            # glued single-letter abbreviation: PBình, TQuảng, XLong...
            if (len(tok) >= 2 and tok[1].isalpha() and tok[1].isupper()):
                if tok[0] in "PpXxFf":
                    ward_markers.append(i)
                elif tok[0] in "Tt":
                    prov_markers.append(i)
        # A province can also appear without a type word/when the last part is
        # simply "HCM", "Hồ Chí Minh"...  Recognize such a suffix
        # when a ward marker already exists earlier in the string.
        if ward_markers:
            prov_keys = self._index["province"].key_ids
            for i in range(1, len(toks)):
                if i in prov_markers:
                    continue
                if self._key(" ".join(toks[i:])) in prov_keys:
                    prov_markers.append(i)
        out = []
        for wi in ward_markers:
            for pi in prov_markers:
                if pi <= wi:
                    continue
                district_end = ([d for d in district_starts if wi < d < pi]
                                + [c for c in city_starts if wi < c < pi])
                ward_end = min(district_end) if district_end else pi
                if ward_end <= wi:
                    continue
                street = (text[raw_toks[0][0]:raw_toks[wi][0]].strip(" ,;/-")
                          if wi > 0 else "")
                ward = text[raw_toks[wi][0]:raw_toks[ward_end][0]].strip(" ,;/-")
                prov = text[raw_toks[pi][0]:].strip(" ,;/-")
                if prov:
                    out.append((street, ward, prov))
        return out

    def _suffix_parse(self, text, matcher=None):
        """Right-to-left fallback for a comma-less address without type words.

        Comma-less examples such as
        "4 Đường Công Tâm Tả Van T. Lào Cai" and
        "NNgô Yến Phương 45 Bá Xuyên Thái Nguyên".  Try the province as a
        suffix, then the ward as a suffix of the remainder, then the street.
        """
        raw_toks = self._tokenize(text)
        toks = [t for _, _, t in raw_toks]
        n = len(toks)
        if n == 0:
            return None, None, 0

        def match(a, b, role, use_fuzzy=True):
            if a >= b:
                return None
            text_part = text[raw_toks[a][0]:raw_toks[b - 1][1]]
            if matcher is not None:
                return matcher(text_part, role, use_fuzzy)
            return self._match_segment(text_part, role,
                                       use_fuzzy=use_fuzzy)

        prov_start = n
        prov_match = None
        best_prov_key = None
        prov_candidates = {}
        # Province names can have a prefix (T., Tỉnh, TP., Thành phố), so
        # inspect the last few tokens.  Prefer the lowest distance; among equal
        # distances prefer the longer suffix so "Tỉnh Ninh Bình" keeps "Tỉnh"
        # out of the ward position.  Do not stop at the first fuzzy match:
        # "A193 Trường Ninh Quảng Trị" must not cut the suffix at
        # "Ninh Quảng Trị" (fuzzy) when "Quảng Trị" is exact.
        for i in range(max(0, n - 6), n):
            m = match(i, n, "province")
            if m is None:
                continue
            prov_candidates[i] = m
            # A last-resort initialism ("Thành Huế" -> "Thanh Hóa", quality
            # ~40) must not beat a real suffix such as "Huế" just because it
            # covers more tokens at the same string distance.
            key = (0 if m.quality >= 60.0 else 1, m.dist, i)
            if best_prov_key is None or key < best_prov_key:
                best_prov_key = key
                prov_start = i
                prov_match = m

        # "Tuệ Tĩnh Sơn La": the selected longer suffix is "Tĩnh Sơn La"
        # (Tỉnh = label, Sơn La = province), but "Tĩnh" actually finishes the
        # ward "Tuệ Tĩnh".  If every removed token is a valid province label
        # and a real ward ends at the base province, prefer the base start.
        if prov_match is not None and prov_match.removed > 0:
            label_end = prov_start + prov_match.removed
            if label_end <= n and all(
                    self._token_removable(toks[k], toks[k:], False, "province")
                    for k in range(prov_start, label_end)):
                ward_ends = any(
                    (lambda wm: wm is not None
                     and self._acc(wm.text) == self._acc(wm.name))(
                        match(j, label_end, "ward", False))
                    for j in range(max(0, label_end - 5), label_end))
                if ward_ends and label_end in prov_candidates:
                    prov_start = label_end
                    prov_match = prov_candidates[label_end]

        base_prefix_end = prov_start if prov_match is not None else n

        # Noisy no-comma rows may contain "..., Quận X, Tỉnh Y" (or Q./H.).
        # Try the normal split and the likely district cuts; the best-scoring
        # parse wins.  This keeps "H. Yên Phụ" (Hẻm) safe while fixing
        # "Xã ... H. Tiểu Cần Tỉnh ...".
        full_cuts = (self._district_group_starts(toks, 0, base_prefix_end)
                     + [i for i in range(base_prefix_end)
                        if self._is_city_marker(toks, i)])
        abbrev_cuts = [i for i in range(base_prefix_end)
                       if self._is_abbrev_district_marker(toks, i)]
        prefix_ends = []
        if full_cuts:
            prefix_ends.append(max(full_cuts))
        if abbrev_cuts:
            prefix_ends.append(max(abbrev_cuts))
        prefix_ends.append(base_prefix_end)
        prefix_ends = list(dict.fromkeys(prefix_ends))

        def parse_prefix(prefix_end):
            best = None
            best_result = None
            best_reliable = 0

            def consider(street_match, ward_match, prov_match):
                nonlocal best, best_result, best_reliable
                if (street_match is None and ward_match is None
                        and prov_match is None):
                    return
                matches = [street_match, ward_match, prov_match]
                q = self._quality(self._ROLES, matches)
                if best is None or q > best:
                    best = q
                    best_reliable = sum(
                        1 for m in matches
                        if m is not None and (m.dist == 0 or m.quality >= 98.0))
                    best_result = {
                        "street": street_match.name if street_match else None,
                        "ward": ward_match.name if ward_match else None,
                        "province": prov_match.name if prov_match else None,
                    }

            ward_candidates = []
            ward_marker = any(
                t.casefold() in {"phường", "xã", "p", "x", "f", "tt",
                                 "thị", "trấn", "đặc"}
                or t.casefold().startswith(("phường", "xã", "thịtrấn", "đặckhu"))
                for t in toks[:prefix_end]
            )
            # A fuzzy ward after only a house-number prefix (e.g. "A", "193")
            # is usually a street name misread as an admin unit.
            starts_house = bool(toks) and (
                any(c.isdigit() for c in toks[0])
                or (len(toks[0]) == 1 and toks[0].isalpha()
                    and toks[0].isupper()))

            def ward_ok(j, wm):
                if wm.dist <= 0 or ward_marker or not starts_house:
                    return True
                house_prefix = all(
                    any(c.isdigit() for c in t)
                    or (len(t) == 1 and t.isalpha() and t.isupper())
                    for t in toks[:j])
                return not (j == 0 or house_prefix)

            # Exact/abbreviation ward matches first.  With a 10k+ ward list
            # every fuzzy suffix scan is expensive, and one exact ward is
            # nearly always the intended boundary.  Fall back to fuzzy only
            # when no cheap ward suffix exists.
            for j in range(max(0, prefix_end - 6), prefix_end):
                wm = match(j, prefix_end, "ward", False)
                if wm is not None and ward_ok(j, wm):
                    ward_candidates.append((j, wm))
            if not ward_candidates:
                for j in range(max(0, prefix_end - 6), prefix_end):
                    wm = match(j, prefix_end, "ward")
                    if wm is not None and ward_ok(j, wm):
                        ward_candidates.append((j, wm))

            # If the whole prefix is a ward, there is no street before it.
            if ward_candidates and ward_candidates[0][0] == 0:
                wm0 = ward_candidates[0][1]
                first_tok = toks[0] if prefix_end > 0 else ""
                low_first = first_tok.casefold()
                pure_ward = (
                    wm0.removed == 0
                    or low_first in {"phường", "xã", "p", "x", "f", "tt",
                                     "thị", "trấn", "đặc"}
                    or low_first.startswith(("phường", "xã", "thị trấn",
                                             "đặc khu"))
                    or (len(first_tok) > 1 and first_tok[0] in "PpXxFf"
                        and first_tok[1].isupper())
                )
                consider(None, wm0, prov_match)
                if pure_ward:
                    return best_result, best, best_reliable

            # Street before a ward; prefer the longest ward suffix, but keep
            # the best quality if several short suffixes happen to match.
            for j, wm in sorted(ward_candidates):
                if j <= 0:
                    continue
                sm = match(0, j, "street")
                if sm is None:
                    # A recipient name or other junk may precede the street
                    # ("Nguyễn Văn A 4 Đường Yên Phụ ...").  Try exact street
                    # matches after dropping up to 8 leading tokens.
                    for a in range(1, min(j, 9)):
                        candidate_match = match(a, j, "street", False)
                        if (candidate_match is not None
                                and candidate_match.quality >= 90.0):
                            sm = candidate_match
                            break
                if sm is not None:
                    consider(sm, wm, prov_match)

            # No ward, or none of the ward splits also gave a street: try the
            # whole remaining prefix as a street.
            if prefix_end > 0:
                sm = match(0, prefix_end, "street")
                if sm is None:
                    for a in range(1, min(prefix_end, 9)):
                        candidate_match = match(a, prefix_end, "street", False)
                        if (candidate_match is not None
                                and candidate_match.quality >= 90.0):
                            sm = candidate_match
                            break
                if sm is not None:
                    consider(sm, None, prov_match)

            if best_result is None and prov_match is not None:
                consider(None, None, prov_match)
            return best_result, best, best_reliable

        overall = None
        for prefix_end in prefix_ends:
            result = parse_prefix(prefix_end)
            if result[0] is None:
                continue
            if (overall is None
                    or (result[1], result[2]) > (overall[1], overall[2])):
                overall = result
            # A district cut that already produced all three fields is very
            # likely the intended parse.  Do not pay for the expensive
            # uncut normal parse (the "H. Yên Phụ" Hẻm fallback is only
            # needed when this cut does not produce a full address).
            if (result[0]["street"] is not None
                    and result[0]["ward"] is not None
                    and result[0]["province"] is not None
                    and result[2] >= 2):
                break
        return overall if overall is not None else (None, None, 0)

    def _looks_province(self, text):
        toks = [t for _, _, t in self._tokenize(text)]
        if not toks:
            return False
        low = toks[0].casefold()
        if (low in ("tỉnh", "thành", "tp", "t")
                or low.startswith(("tỉnh", "thànhphố", "tp"))):
            return True
        return bool(self._index["province"].exact(self._key(text)))

    def _looks_street(self, text):
        toks = [t for _, _, t in self._tokenize(text)]
        if not toks:
            return False
        low = toks[0].casefold()
        if any(c.isdigit() for c in toks[0]):
            return True
        if low in ("đường", "phố", "ngõ", "hẻm", "ngách", "kiệt"):
            return True
        return bool(self._index["street"].exact(self._key(text)))

    def _quality(self, roles, matches):
        by_role = dict(zip(roles, matches))
        total = 0.0
        for role in self._ROLES:
            m = by_role.get(role)
            if m is None:
                total -= 1000.0
            else:
                total += m.quality - (1.0 if m.is_alias else 0.0)
        # order prior: street -> ward -> province is the canonical layout
        seq = "".join({"street": "S", "ward": "W", "province": "P"}[role]
                      for role, m in zip(roles, matches) if m is not None)
        if seq == "SWP":
            total += 5.0
        elif seq == "PWS":
            total += 1.0
        elif seq in ("SW", "SP", "WP", "S", "W", "P"):
            total += 2.0
        return total

    @staticmethod
    def _permutations(roles):
        if len(roles) == 1:
            return [(roles[0],)]
        if len(roles) == 2:
            return [(roles[0], roles[1]), (roles[1], roles[0])]
        return [(roles[0], roles[1], roles[2]),
                (roles[0], roles[2], roles[1]),
                (roles[1], roles[0], roles[2]),
                (roles[1], roles[2], roles[0]),
                (roles[2], roles[0], roles[1]),
                (roles[2], roles[1], roles[0])]

    def _solve(self, text):
        segments = self._split_segments(text)
        if not segments:
            return {r: self._default[r] for r in self._ROLES}
        n = len(segments)

        # Reuse segment/role matches inside one address.  Trying all role
        # permutations otherwise repeats the same expensive street fuzzy
        # search up to six times.  The small street-fuzzy budget keeps a
        # malformed comma-less row from spending hundred of milliseconds on
        # guesses that are not going to match.
        match_cache = {}
        fuzzy_budget = [self._STREET_FUZZY_BUDGET]

        def match_seg(seg_text, role, use_fuzzy=True):
            key = (seg_text, role, use_fuzzy)
            if key not in match_cache:
                if use_fuzzy:
                    cached_exact = match_cache.get((seg_text, role, False))
                    if cached_exact is not None:
                        match_cache[key] = cached_exact
                        return cached_exact
                match_cache[key] = self._match_segment(seg_text, role,
                                                       fuzzy_budget,
                                                       use_fuzzy)
            return match_cache[key]

        role_order = self._ROLE_ORDER

        def match_group(groups, roles, use_fuzzy=True):
            out = [None] * len(roles)
            for idx in sorted(range(len(roles)), key=lambda i: role_order[roles[i]]):
                out[idx] = match_seg(groups[idx], roles[idx], use_fuzzy)
            return out

        def match_group_exact(groups, roles):
            out = [None] * len(roles)
            for idx in sorted(range(len(roles)), key=lambda i: role_order[roles[i]]):
                m = match_seg(groups[idx], roles[idx], False)
                if m is None or m.dist != 0:
                    return None
                out[idx] = m
            return out

        # Fast path: standard address has exactly three comma-separated parts
        # in street, ward, province order.  Match province -> ward -> street so
        # an expensive street fuzzy search can never starve exact admin matches.
        if len(segments) == 3:
            matches = match_group(segments, self._ROLES)
            if (all(m is not None for m in matches)
                    and all(m.dist == 0 or m.quality >= 98.0
                            for m in matches)):
                return {r: m.name for r, m in zip(self._ROLES, matches)}
            # Canonical three-part address with one component outside the
            # supplied lists (slide-6 example 2): return the two valid fields
            # and null for the missing one instead of trying every role
            # permutation and running huge fuzzy searches on the wrong lists.
            if sum(m is not None for m in matches) >= 2 and all(
                    m is None or m.dist == 0 or m.quality >= 98.0
                    for m in matches):
                return {r: (m.name if m is not None else None)
                        for r, m in zip(self._ROLES, matches)}

        best = None
        best_matches = None
        best_roles = None
        best_reliable = 0

        def consider(groups, roles):
            nonlocal best, best_matches, best_roles, best_reliable
            if len(groups) != len(roles):
                return
            matches = match_group(groups, roles)
            if all(m is None for m in matches):
                return
            q = self._quality(roles, matches)
            if best is None or q > best:
                best = q
                best_matches = matches
                best_roles = roles
                best_reliable = sum(
                    1 for m in matches
                    if m is not None and (m.dist == 0 or m.quality >= 98.0))

        markers = self._marker_triples(text) if n < 3 else []
        for groups in markers:
            if self._out_of_time():
                break
            consider(groups, ("street", "ward", "province"))

        # For 2 or 3 groups, try all role permutations.
        if n == 3:
            # Seed canonical (street, ward, province) from match_cache before
            # checking permutations so a deadline hit never loses valid matches.
            consider(segments, self._ROLES)
            for roles in self._permutations(self._ROLES):
                if roles == self._ROLES:
                    continue
                if self._out_of_time():
                    break
                consider(segments, roles)
        elif n == 2:
            for i in range(len(self._ROLES)):
                if self._out_of_time():
                    break
                for j in range(len(self._ROLES)):
                    if self._out_of_time():
                        break
                    if i != j:
                        consider(segments, (self._ROLES[i], self._ROLES[j]))
        elif n == 1:
            suffix_result, suffix_quality, suffix_reliable = self._suffix_parse(text, match_seg)
            # When two or more boundary matches are reliable, the suffix parse
            # already found a multi-field address.  Do not run three extra
            # whole-string street/ward/province matches (the street one is a
            # large fuzzy search and dominated no-comma runtime).
            if (suffix_result is not None and suffix_reliable >= 2
                    and (best is None or suffix_quality > best)):
                return suffix_result
            # A long comma-less, marker-less string is not safely split into
            # three fields; avoid a large fuzzy search that could break the
            # 0.1 s limit.
            if not markers and len(self._tokenize(text)) <= 8:
                for role in self._ROLES:
                    if self._out_of_time():
                        break
                    consider(segments, (role,))
            # A suffix parse with several fields usually beats a whole-string
            # single-field match, but do not let a fuzzy hallucination
            # (e.g. one street name cut into two fuzzy admin fields) hide a
            # reliable whole-segment street/ward match.
            if suffix_result is not None and (best is None or suffix_quality > best):
                if not (best is not None and suffix_reliable == 0):
                    return suffix_result
        else:
            # n >= 4: common cases are an extra junk prefix/suffix (recipient
            # without phone, country, postcode).  Try the first/last three
            # segments quickly; a district segment is protected by the
            # extra-segment type checks.
            if n >= 4:
                if not any(self._looks_province(s) for s in segments[3:]):
                    ms = match_group_exact(segments[:3], self._ROLES)
                    if ms is not None:
                        return {r: m.name for r, m in zip(self._ROLES, ms)}
                if not any(self._looks_street(s) for s in segments[:-3]):
                    ms = match_group_exact(segments[-3:], self._ROLES)
                    if ms is not None:
                        return {r: m.name for r, m in zip(self._ROLES, ms)}
                # Drop one or more non-field segments (district, extra
                # junk) while keeping street/ward/province in that order.  Do
                # not drop a later segment that itself looks like the province.
                for combo in combinations(range(n), 3):
                    if self._out_of_time():
                        break
                    if any(self._looks_province(segments[j])
                           for j in range(combo[2] + 1, n)):
                        continue
                    groups = tuple(segments[i] for i in combo)
                    ms = match_group_exact(groups, self._ROLES)
                    if ms is not None:
                        return {r: m.name for r, m in zip(self._ROLES, ms)}
            # either extra commas inside a component (merge adjacent parts) or
            # an extra component such as an old district (drop some segments).
            groupings = set()
            for combo in combinations(range(n), 3):
                if len(combo) == 3:
                    groupings.add(tuple(segments[i] for i in combo))
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    groupings.add((" ".join(segments[:i]),
                                   " ".join(segments[i:j]),
                                   " ".join(segments[j:])))
            for groups in groupings:
                for roles in self._permutations(self._ROLES):
                    if self._out_of_time():
                        break
                    consider(groups, roles)
                if self._out_of_time():
                    break

        if best_matches is None:
            return {r: self._default[r] for r in self._ROLES}

        out = {r: self._default[r] for r in self._ROLES}
        for role, m in zip(best_roles or (), best_matches):
            if m is not None:
                out[role] = m.name
        return out

    # ------------------------------------------------------------ public API
    @staticmethod
    def _clean_extra(text):
        has_zero = "0" in text
        for _ in range(2):
            if has_zero:
                text = Solution._RE_TRAILING_PHONE.sub("", text).strip(" ,;")
            text = Solution._RE_TRAILING_COUNTRY.sub("", text).strip(" ,;")
        # A leading address label ("Địa chỉ:", "Đ/c:", "Address:").
        if text[:1] in "ĐđDdAa":
            text = Solution._RE_LEADING_LABEL.sub("", text)
        # A recipient name + phone number before the address.  The lookahead
        # keeps a trailing-only phone from swallowing the whole address.
        if has_zero:
            text = Solution._RE_LEADING_PHONE.sub("", text)
        return text.strip(" ,;")

    def process(self, s: str):
        if not isinstance(s, str):
            s = "" if s is None else str(s)
        text = unicodedata.normalize("NFC", s).strip()
        if not text:
            return {r: self._default[r] for r in self._ROLES}
        text = self._clean_extra(text)
        self._deadline = time.perf_counter() + self._TIME_BUDGET
        try:
            out = self._solve(text)
        finally:
            self._deadline = None
        out = self._infer_province_from_ward(out)
        return {
            "province": out.get("province", self._default["province"]),
            "ward": out.get("ward", self._default["ward"]),
            "street": out.get("street", self._default["street"]),
        }
