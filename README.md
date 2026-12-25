# TSB Auto Fish (External Computer-Vision Macro)

Tool tự động câu cá bên ngoài màn hình cho **The Strongest Battlegrounds (Roblox)** trên Windows bằng Python + OpenCV + Win32 API.

- **Chỉ nhận diện riêng cửa sổ Roblox (`RobloxPlayerBeta.exe`):** Dùng Win32 `PrintWindow` chụp trực tiếp khung hình cửa sổ Roblox (kể cả khi cửa sổ Debug `F7` hay ứng dụng khác đè lên trên, hỗ trợ cả chế độ cửa sổ nhỏ / đa màn hình) và chỉ gửi phím/chuột khi đúng tiến trình Roblox đang focus (không bao giờ nhận nhầm tab Chrome hay cửa sổ khác có chữ "Roblox" trên tiêu đề).
- **Không can thiệp bộ nhớ, không inject game** — chỉ đọc hình ảnh cửa sổ và gửi phím/chuột chuẩn hệ điều hành.
- **Tự phát hiện `[E] Lake / Fish`:** Nếu lần nhấn `E` chưa ăn (prompt vẫn còn trên màn hình), tool tự bấm lại ngay mà không phải đợi hết timeout.
- **Tự mở hộp quà (`OPEN PRESENT`):** Khi câu trúng hộp quà Giáng Sinh, tool tự phát hiện nút **`OPEN PRESENT`** ở phía dưới màn hình, tự đưa chuột click mở quà rồi quay lại câu tiếp không bị kẹt.
- **Tự nhận diện hướng mặt hồ & nhích bước thông minh:** Nhận diện hướng nước hồ (`FRONT / LEFT / RIGHT / BACK`) so với góc nhìn nhân vật. Tự động tiến nhẹ 1–2 bước về phía hồ sau mỗi 1–2 lần câu (tự lùi lại nếu nhích lố làm mất `[E]`), và tự nhích tìm lại `[E]` theo hướng hồ nếu bị đẩy lệch.
- **Tự nhận diện `!` cá cắn & minigame kéo cá bằng PD Controller:** Chống nhiễu tay quay cần câu, tự bỏ qua thanh câu của người chơi khác, hỗ trợ mọi màu cá và mọi trạng thái màu của thanh bắt cá.
- **Tự tạm dừng khi Alt-Tab** sang cửa sổ khác ngoài Roblox.

---

## Cách tải và sử dụng (Cực dễ)

### Cách 1: Tải bản `.exe` dùng ngay (Không cần cài Python)
1. Vào mục **Releases** ở bên phải trang GitHub này.
2. Tải file **`TSB-Auto-Fish-Windows.zip`** và giải nén ra một thư mục.
3. Mở game Roblox, đứng sát hồ câu sao cho hiện nút **`[E] Lake / Fish`**.
4. Nháy đúp **`TSB-Auto-Fish.exe`**, chuyển sang cửa sổ Roblox rồi nhấn **`F6`** để chạy.

### Cách 2: Chạy trực tiếp từ mã nguồn (1 cú nháy đúp)
1. Nhấn **Code → Download ZIP** rồi giải nén (hoặc `git clone` repo này).
2. Nháy đúp **`run.bat`** — script sẽ tự kiểm tra Python, tự cài các thư viện trong `requirements.txt` ở lần chạy đầu rồi mở tool luôn.

*(Nếu muốn tự đóng gói ra file `.exe` + `.zip` trên máy mình, chỉ cần nháy đúp **`build_exe.bat`**).*

---

## Phím tắt toàn cục

| Phím | Chức năng |
| :--- | :--- |
| **`F6`** | Bắt đầu / Tạm dừng (Start / Pause) |
| **`F7`** | Bật / Tắt cửa sổ Debug xem khung nhận diện trực tiếp |
| **`F8`** | **Dừng khẩn cấp (Kill Switch)** — nhả chuột/phím ngay lập tức và thoát |
| **`F9`** | Chụp ảnh debug (`debug_out/snap_*.png`) để kiểm tra nếu cần căn chỉnh |

---

## Mẹo chạy ổn định

1. Đứng cố định sát mặt hồ sao cho thấy rõ **`[E] Lake / Fish`**, hướng camera nhìn thẳng vào nhân vật và mặt hồ.
2. Lần đầu nên mở cửa sổ Debug (`F7`) khi bot đang `PAUSED` và tự câu thử 1 con để kiểm tra khung nhận diện (`[E] PROMPT`, `BITE !`, `Track`, `Bar`, `Fish`) đã bám chuẩn chưa.
3. Nên treo ở khu vực vắng hoặc Private Server để tránh người chơi PvP đánh làm lệch góc camera.

---

## Tinh chỉnh nhanh trong `config.json`

File `config.json` nằm ngay cạnh `bot.py` / `TSB-Auto-Fish.exe` (nếu thiếu sẽ tự tạo mặc định):

- **`fishing.cast_hold_sec`** (`0.95`): Thời gian giữ phím `E` để đầy vòng quăng cần.
- **`fishing.post_cast_delay_sec`** (`0.85`): Thời gian chờ ngay sau khi thả `E`.
- **`fishing.e_retry_check_delay_sec`** (`0.35`): Sau khi quăng cần, nếu `[E] Lake / Fish` vẫn còn hiện thì tự nhấn lại `E`.
- **`fishing.auto_open_present`** (`true`): Tự click nút **`OPEN PRESENT`** khi câu trúng hộp quà (đợi `open_present_delay_sec = 1.3s` rồi câu tiếp).
- **`fishing.hook_action`** (`"click"`): Thao tác giật cần khi thấy `!` (`"click"`, `"e"`, hoặc `"space"`).
- **`controller.kd_bar`** (`0.16`): Độ hãm quán tính thanh bắt cá (tăng lên `0.20`–`0.24` nếu thanh bị vọt lố; giảm xuống `0.11` nếu phản ứng hơi chậm).
- **`recovery.detect_facing_direction`** (`true`): Tự phát hiện hướng nước hồ (`FRONT / LEFT / RIGHT / BACK`) để chọn đúng phím tiến (`W/A/S/D`) theo góc nhìn hiện tại.
- **`recovery.step_forward_every_catches`** (`2`): Sau mỗi N lần câu sẽ tự tiến nhẹ về phía hồ (`1` hoặc `2` bước theo `step_forward_steps`, tự lùi 1 bước nếu nhích lố mất `[E]`; đặt `0` để tắt).
- **`recovery.enabled`** (`true`): Tự nhích tìm lại `[E] Lake / Fish` quanh vị trí gốc nếu bị trượt/đẩy lệch (chỉnh độ dài mỗi bước qua `step_hold_sec`, mặc định `0.22s`).
- **`safety.capture_roblox_only`** (`true`): Chỉ chụp & nhận diện riêng cửa sổ tiến trình `RobloxPlayerBeta.exe` (bỏ qua mọi cửa sổ đè lên trên; đổi thành `false` nếu muốn quay lại chụp toàn màn hình desktop).
- **`safety.only_when_roblox_focused`** (`true`): Chỉ gửi chuột/phím khi đúng cửa sổ `RobloxPlayerBeta.exe` đang được chọn.
