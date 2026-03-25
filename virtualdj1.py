import cv2
import mediapipe as mp
import pygame
import numpy as np
import math
import time
import os
from pathlib import Path
import threading
from mutagen.mp3 import MP3
from mutagen.id3 import ID3NoHeaderError
import librosa
import soundfile as sf
import sounddevice as sd


class UIElement:
    def __init__(self, x, y, width, height, element_type, label="", deck=None):
        self.x = int(x)
        self.y = int(y)
        self.width = int(width)
        self.height = int(height)
        self.type = element_type  # 'button', 'slider', 'knob', 'crossfader', 'waveform', 'turntable'
        self.label = label
        self.deck = deck  # 'A' or 'B' for deck-specific controls
        self.is_hovered = False
        self.is_active = False
        self.value = 0.5  # Default middle position for sliders/knobs
        self.last_interaction = 0
        self.rotation = 0  # For knobs and turntables
        self.waveform_data = None
        self.playback_position = 0
        self.turntable_image = None  # For turntable album art
        self.turntable_angle = 0  # Current rotation angle

    def is_point_inside(self, x, y):
        if self.type == 'knob' or self.type == 'turntable':
            # Circular hit detection for knobs and turntables
            center_x = self.x + self.width // 2
            center_y = self.y + self.height // 2
            distance = math.sqrt((x - center_x)**2 + (y - center_y)**2)
            return distance <= self.width // 2
        else:
            return (self.x <= x <= self.x + self.width and
                    self.y <= y <= self.y + self.height)

    def draw(self, frame, colors):
        if self.type == 'button':
            self.draw_button(frame, colors)
        elif self.type == 'slider':
            self.draw_vertical_slider(frame, colors)
        elif self.type == 'knob':
            self.draw_knob(frame, colors)
        elif self.type == 'crossfader':
            self.draw_crossfader(frame, colors)
        elif self.type == 'waveform':
            self.draw_waveform(frame, colors)
        elif self.type == 'turntable':
            self.draw_turntable(frame, colors)

    def draw_button(self, frame, colors):
        color = colors['accent'] if self.is_active else colors['primary'] if self.is_hovered else colors['secondary']
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.width, self.y + self.height), color, -1)
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.width, self.y + self.height), colors['text'], 2)

        # Button text (monospace font)
        text_size = cv2.getTextSize(self.label, cv2.FONT_HERSHEY_PLAIN, 1.0, 1)[0]
        text_x = self.x + (self.width - text_size[0]) // 2
        text_y = self.y + (self.height + text_size[1]) // 2
        cv2.putText(frame, self.label, (text_x, text_y), cv2.FONT_HERSHEY_PLAIN, 1.0, colors['bg'], 1)

    def draw_vertical_slider(self, frame, colors):
        # Slider track
        track_x = self.x + self.width // 2
        cv2.line(frame, (track_x, self.y), (track_x, self.y + self.height), colors['inactive'], 4)

        # Slider handle
        handle_y = self.y + int(self.height * (1 - self.value))  # Inverted for volume
        handle_color = colors['accent'] if self.is_hovered else colors['primary']
        cv2.circle(frame, (track_x, handle_y), 8, handle_color, -1)
        cv2.circle(frame, (track_x, handle_y), 8, colors['text'], 2)

        # Slider label (monospace font)
        cv2.putText(frame, self.label, (self.x - 20, self.y - 10), cv2.FONT_HERSHEY_PLAIN, 1.0, colors['text'], 1)

        # Inside the draw_vertical_slider method of the UIElement class
        if self.label == 'TEMPO':
            # Calculate tempo percentage (0.5-1.5 maps to 50%-150%)
            tempo_percentage = int((0.5 + self.value) * 100)
            cv2.putText(frame, f"{tempo_percentage}%", (self.x + 25, self.y + self.height // 2),
                        cv2.FONT_HERSHEY_PLAIN, 1.0, colors['text'], 1)

    def draw_knob(self, frame, colors):
        center_x = self.x + self.width // 2
        center_y = self.y + self.height // 2
        radius = self.width // 2

        # Knob background
        color = colors['primary'] if self.is_hovered else colors['secondary']
        cv2.circle(frame, (center_x, center_y), radius, color, -1)
        cv2.circle(frame, (center_x, center_y), radius, colors['text'], 2)

        # Knob indicator line
        angle = -135 + (self.value * 270)  # -135 to +135 degrees
        line_length = radius - 5
        end_x = center_x + int(line_length * math.cos(math.radians(angle)))
        end_y = center_y + int(line_length * math.sin(math.radians(angle)))
        cv2.line(frame, (center_x, center_y), (end_x, end_y), colors['accent'], 3)

        # Knob label (monospace font)
        cv2.putText(frame, self.label, (self.x - 10, self.y + self.height + 20),
                   cv2.FONT_HERSHEY_PLAIN, 1.0, colors['text'], 1)

    def draw_crossfader(self, frame, colors):
        # Crossfader track
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.width, self.y + self.height), colors['inactive'], -1)
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.width, self.y + self.height), colors['text'], 2)

        # Crossfader handle
        handle_x = self.x + int(self.width * self.value)
        handle_color = colors['accent'] if self.is_hovered else colors['primary']
        cv2.rectangle(frame, (handle_x - 10, self.y - 5), (handle_x + 10, self.y + self.height + 5), handle_color, -1)
        cv2.rectangle(frame, (handle_x - 10, self.y - 5), (handle_x + 10, self.y + self.height + 5), colors['text'], 2)

        # Labels (monospace font)
        cv2.putText(frame, "A", (self.x - 15, self.y + self.height // 2), cv2.FONT_HERSHEY_PLAIN, 1.2, colors['text'], 1)
        cv2.putText(frame, "B", (self.x + self.width + 5, self.y + self.height // 2), cv2.FONT_HERSHEY_PLAIN, 1.2, colors['text'], 1)

    def draw_waveform(self, frame, colors):
        # Waveform background
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.width, self.y + self.height), colors['bg'], -1)
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.width, self.y + self.height), colors['text'], 1)

        if self.waveform_data is not None and len(self.waveform_data) > 0:
            # Draw waveform
            center_y = self.y + self.height // 2
            step = len(self.waveform_data) // self.width

            for i in range(0, self.width - 1, 2):
                sample_idx = min(i * step, len(self.waveform_data) - 1)
                amplitude = self.waveform_data[sample_idx]
                wave_height = int(amplitude * self.height // 2)

                cv2.line(frame, (self.x + i, center_y - wave_height),
                        (self.x + i, center_y + wave_height), colors['secondary'], 1)

            # Draw playback position
            progress_x = self.x + int(self.width * self.playback_position)
            cv2.line(frame, (progress_x, self.y), (progress_x, self.y + self.height), colors['accent'], 2)

    def draw_turntable(self, frame, colors):
        """Draw a turntable with spinning album art"""
        center_x = self.x + self.width // 2
        center_y = self.y + self.height // 2
        radius = self.width // 2

        # Draw turntable base (dark circle)
        cv2.circle(frame, (center_x, center_y), radius + 5, (30, 30, 40), -1)
        cv2.circle(frame, (center_x, center_y), radius + 5, colors['text'], 2)

        # Draw vinyl record ring
        cv2.circle(frame, (center_x, center_y), radius, (40, 40, 50), -1)
        cv2.circle(frame, (center_x, center_y), radius - 3, (20, 20, 30), 2)

        # Draw album art if available
        if self.turntable_image is not None:
            # Scale the image relative to the turntable radius
            art_size = int(radius * 1.8)  # Adjusted for better visibility
            scaled_image = cv2.resize(self.turntable_image, (art_size, art_size))

            # Rotate the image
            rotated_image = self.rotate_image(scaled_image, self.turntable_angle)

            # Create circular mask with smaller radius to fit inside turntable
            mask = np.zeros((rotated_image.shape[0], rotated_image.shape[1]), dtype=np.uint8)
            cv2.circle(mask, (rotated_image.shape[1] // 2, rotated_image.shape[0] // 2),
                      art_size // 2 - 5, 255, -1)

            # Apply mask
            masked_image = cv2.bitwise_and(rotated_image, rotated_image, mask=mask)

            # Calculate position to place the image
            img_x = center_x - rotated_image.shape[1] // 2
            img_y = center_y - rotated_image.shape[0] // 2

            # Blend the image onto the frame
            for c in range(3):
                frame_region = frame[max(0, img_y):min(frame.shape[0], img_y + rotated_image.shape[0]),
                                    max(0, img_x):min(frame.shape[1], img_x + rotated_image.shape[1]), c]

                mask_region = mask[max(0, -img_y):max(0, -img_y) + frame_region.shape[0],
                                  max(0, -img_x):max(0, -img_x) + frame_region.shape[1]]

                img_region = masked_image[max(0, -img_y):max(0, -img_y) + frame_region.shape[0],
                                         max(0, -img_x):max(0, -img_x) + frame_region.shape[1], c]

                if frame_region.shape == mask_region.shape and frame_region.shape == img_region.shape:
                    frame[max(0, img_y):min(frame.shape[0], img_y + rotated_image.shape[0]),
                         max(0, img_x):min(frame.shape[1], img_x + rotated_image.shape[1]), c] = \
                        np.where(mask_region > 0, img_region, frame_region)

        # Draw center spindle
        cv2.circle(frame, (center_x, center_y), 8, (80, 80, 90), -1)
        cv2.circle(frame, (center_x, center_y), 4, (150, 150, 160), -1)

        # Draw tonearm indicator line
        arm_angle = math.radians(self.turntable_angle + 45)
        arm_length = radius - 20
        arm_end_x = center_x + int(arm_length * math.cos(arm_angle))
        arm_end_y = center_y + int(arm_length * math.sin(arm_angle))
        cv2.line(frame, (center_x, center_y), (arm_end_x, arm_end_y), colors['accent'], 2)

    def rotate_image(self, image, angle):
        """Rotate an image around its center"""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)

        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)

        # Perform rotation
        rotated = cv2.warpAffine(image, rotation_matrix, (width, height),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0))
        return rotated


class ChatBot:
    def __init__(self):
        self.is_open = False
        self.messages = []
        self.current_input = ""
        self.is_typing = False
        self.typing_message = ""
        self.typing_index = 0
        self.typing_speed = 0.015  # seconds per character (doubled speed)
        self.last_typing_time = 0
        self.response_queue = []
        self.response_index = 0
        self.waiting_for_response = False
        self.waiting_for_delay = False
        self.delay_start_time = 0
        self.response_delay = 2.0  # 2 second pause before responding

    def add_user_message(self, message):
        """Add a user message and queue responses"""
        self.messages.append({"role": "user", "text": message})

        # Queue the predefined responses
        self.response_queue = [
            "Currently, you are playing 'Feeling Myself' by Nicki Minaj featuring Beyonce (originally 139 bpm) and 'LET ME SEE YA MOVE!' by Lumi Athena (originally 147 bpm). You are playing both songs at around 147 bpm. How can I assist you more?",
            "You're welcome Aaron. Let me know if you have any questions."
        ]
        self.response_index = 0
        # Set delay before starting to type (2 second pause)
        self.response_delay = 2.0
        self.delay_start_time = time.time()
        self.waiting_for_delay = True

    def start_typing_response(self):
        """Start typing the next response"""
        if self.response_index < len(self.response_queue):
            self.is_typing = True
            self.typing_message = self.response_queue[self.response_index]
            self.typing_index = 0
            self.last_typing_time = time.time()
            self.waiting_for_response = True

    def update(self):
        """Update typing animation"""
        current_time = time.time()

        # Handle 2 second delay before starting to type
        if self.waiting_for_delay:
            if current_time - self.delay_start_time >= self.response_delay:
                self.waiting_for_delay = False
                self.start_typing_response()
            return

        if self.is_typing and self.typing_message:
            if current_time - self.last_typing_time >= self.typing_speed:
                self.typing_index += 1
                self.last_typing_time = current_time

                if self.typing_index >= len(self.typing_message):
                    # Finished typing this message
                    self.messages.append({"role": "assistant", "text": self.typing_message})
                    self.is_typing = False
                    self.typing_message = ""
                    self.typing_index = 0
                    self.response_index += 1

                    # Start next response after a delay
                    if self.response_index < len(self.response_queue):
                        self.waiting_for_delay = True
                        self.delay_start_time = current_time
                    else:
                        self.waiting_for_response = False

    def get_current_typing_text(self):
        """Get the currently displayed typing text"""
        if self.is_typing and self.typing_message:
            return self.typing_message[:self.typing_index] + "_"
        return ""


class VirtualDJMixer:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,  # Support both hands
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Audio configuration
        self.sample_rate = 44100
        self.buffer_size = 1024

        # DJ State
        self.decks = {
            'A': {
                'audio_data': None,
                'song_info': None,
                'is_playing': False,
                'is_paused': False,
                'position': 0,
                'duration': 0,
                'volume': 0.7,
                'tempo': 1.0,
                'eq': {'high': 0.5, 'mid': 0.5, 'low': 0.5},
                'waveform_data': None,
                'tempo_buffer': None,
                'phase_accumulator': 0
            },
            'B': {
                'audio_data': None,
                'song_info': None,
                'is_playing': False,
                'is_paused': False,
                'position': 0,
                'duration': 0,
                'volume': 0.7,
                'tempo': 1.0,
                'eq': {'high': 0.5, 'mid': 0.5, 'low': 0.5},
                'waveform_data': None,
                'tempo_buffer': None,
                'phase_accumulator': 0
            }
        }

        self.crossfader_value = 0.5  # 0 = A only, 1 = B only, 0.5 = center
        self.master_volume = 0.8

        # Gesture state
        self.left_hand_pinch = False
        self.right_hand_pinch = False
        self.left_pinch_point = (0, 0)
        self.right_pinch_point = (0, 0)
        self.interaction_cooldown = 0.3

        # Load songs
        self.songs = []
        self.load_songs()

        # Colors
        self.colors = {
            'bg': (20, 20, 30),
            'primary': (255, 100, 50),
            'secondary': (100, 200, 255),
            'accent': (50, 255, 150),
            'text': (255, 255, 255),
            'inactive': (100, 100, 100),
            'deck_a': (255, 50, 50),
            'deck_b': (50, 50, 255)
        }

        # Initialize ui_elements
        self.ui_elements = {}

        # Camera dimensions (will be set in run)
        self.width = None
        self.height = None

        # Audio stream
        self.audio_stream = None

        # Turntable images
        self.turntable_images = {
            'A': None,
            'B': None
        }
        self.load_turntable_images()

        # Chatbot
        self.chatbot = ChatBot()
        self.chat_input_active = False
        self.chat_input_text = ""

        # Top bar for chat toggle
        self.top_bar_height = 40
        self.chat_dropdown_height = 300
        self.chat_visible = False

    def load_turntable_images(self):
        """Load album art images for turntables"""
        pics_folder = "pics"

        # Load image for deck A
        deck_a_image_path = os.path.join(pics_folder, "feelingmyself.jpg")
        if os.path.exists(deck_a_image_path):
            img = cv2.imread(deck_a_image_path)
            if img is not None:
                # Resize to fit turntable
                self.turntable_images['A'] = cv2.resize(img, (180, 180))
                print(f"Loaded turntable image for Deck A: {deck_a_image_path}")

        # Load image for deck B
        deck_b_image_path = os.path.join(pics_folder, "lets party all night.jpg")
        if os.path.exists(deck_b_image_path):
            img = cv2.imread(deck_b_image_path)
            if img is not None:
                # Resize to fit turntable
                self.turntable_images['B'] = cv2.resize(img, (180, 180))
                print(f"Loaded turntable image for Deck B: {deck_b_image_path}")

    def load_songs(self):
        """Load MP3 files"""
        music_folders = ['music', 'songs', '.']

        for folder in music_folders:
            if os.path.exists(folder):
                for file in os.listdir(folder):
                    if file.lower().endswith(('.mp3', '.wav')):
                        full_path = os.path.join(folder, file)
                        song_info = self.get_song_info(full_path)
                        self.songs.append(song_info)

        if not self.songs:
            print("No audio files found. Add MP3/WAV files to play.")
            self.songs = [
                {'path': None, 'title': 'Demo Track 1', 'artist': 'Demo Artist', 'duration': 180},
                {'path': None, 'title': 'Demo Track 2', 'artist': 'Demo Artist', 'duration': 240}
            ]

    def get_song_info(self, file_path):
        """Extract song metadata"""
        song_info = {
            'path': file_path,
            'title': Path(file_path).stem,
            'artist': 'Unknown Artist',
            'duration': 0
        }

        try:
            if file_path.lower().endswith('.mp3'):
                audio_file = MP3(file_path)
                song_info['duration'] = int(audio_file.info.length)
                if audio_file.tags:
                    song_info['title'] = str(audio_file.tags.get('TIT2', [song_info['title']])[0])
                    song_info['artist'] = str(audio_file.tags.get('TPE1', ['Unknown Artist'])[0])
            else:
                # For WAV files, use librosa to get duration
                y, sr = librosa.load(file_path)
                song_info['duration'] = int(len(y) / sr)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")

        return song_info

    def setup_ui(self):
        """Setup DJ mixer UI layout"""
        # Scaling factors based on camera resolution
        scale_x = self.width / 1280
        scale_y = self.height / 720

        # Adjusted positions to accommodate turntables
        left_section = int(self.width * 0.05)
        right_section = int(self.width * 0.55)
        center_section = int(self.width * 0.5)

        # Standard button and control sizes
        button_width = int(60 * scale_x)
        button_height = int(40 * scale_y)
        knob_size = int(40 * scale_x)
        slider_width = int(20 * scale_x)
        turntable_size = int(200 * scale_x)

        # Vertical positions
        turntable_y = int(120 * scale_y)
        transport_y = int(340 * scale_y)
        waveform_y = int(390 * scale_y)
        eq_y = int(480 * scale_y)
        tempo_vol_y = int(530 * scale_y)
        crossfader_y = int(620 * scale_y)
        load_y = int(670 * scale_y)

        # Turntables
        self.ui_elements['turntable_a'] = UIElement(left_section + 50, turntable_y, turntable_size, turntable_size, 'turntable', 'Turntable A', 'A')
        self.ui_elements['turntable_b'] = UIElement(right_section + 50, turntable_y, turntable_size, turntable_size, 'turntable', 'Turntable B', 'B')

        # Set turntable images
        if self.turntable_images['A'] is not None:
            self.ui_elements['turntable_a'].turntable_image = self.turntable_images['A']
        if self.turntable_images['B'] is not None:
            self.ui_elements['turntable_b'].turntable_image = self.turntable_images['B']

        # Deck A (Left side) controls - evenly spaced transport buttons
        transport_spacing = int(70 * scale_x)  # Even spacing between buttons
        self.ui_elements['play_a'] = UIElement(left_section + 50, transport_y, button_width, button_height, 'button', 'PLAY', 'A')
        self.ui_elements['pause_a'] = UIElement(left_section + 50 + transport_spacing, transport_y, button_width, button_height, 'button', 'PAUSE', 'A')
        self.ui_elements['stop_a'] = UIElement(left_section + 50 + transport_spacing * 2, transport_y, button_width, button_height, 'button', 'STOP', 'A')

        # Deck A waveform
        self.ui_elements['waveform_a'] = UIElement(left_section + 50, waveform_y, int(280 * scale_x), int(70 * scale_y), 'waveform', 'Waveform A', 'A')

        # Deck A EQ knobs
        eq_spacing = 70 * scale_x
        eq_start = left_section + 80 * scale_x
        self.ui_elements['eq_high_a'] = UIElement(int(eq_start), eq_y, knob_size, knob_size, 'knob', 'HIGH', 'A')
        self.ui_elements['eq_mid_a'] = UIElement(int(eq_start + eq_spacing), eq_y, knob_size, knob_size, 'knob', 'MID', 'A')
        self.ui_elements['eq_low_a'] = UIElement(int(eq_start + eq_spacing * 2), eq_y, knob_size, knob_size, 'knob', 'LOW', 'A')

        # Deck A sliders
        self.ui_elements['tempo_a'] = UIElement(left_section + 280 * scale_x, tempo_vol_y, slider_width, int(80 * scale_y), 'slider', 'TEMPO', 'A')
        self.ui_elements['volume_a'] = UIElement(left_section + 320 * scale_x, tempo_vol_y, slider_width, int(80 * scale_y), 'slider', 'VOL', 'A')

        # Deck A tempo increment/decrement buttons
        tempo_btn_size = int(25 * scale_x)
        self.ui_elements['tempo_up_a'] = UIElement(left_section + 250 * scale_x, tempo_vol_y, tempo_btn_size, tempo_btn_size, 'button', '+', 'A')
        self.ui_elements['tempo_down_a'] = UIElement(left_section + 250 * scale_x, tempo_vol_y + int(55 * scale_y), tempo_btn_size, tempo_btn_size, 'button', '-', 'A')

        # Deck B (Right side) controls - evenly spaced transport buttons
        self.ui_elements['play_b'] = UIElement(right_section + 50, transport_y, button_width, button_height, 'button', 'PLAY', 'B')
        self.ui_elements['pause_b'] = UIElement(right_section + 50 + transport_spacing, transport_y, button_width, button_height, 'button', 'PAUSE', 'B')
        self.ui_elements['stop_b'] = UIElement(right_section + 50 + transport_spacing * 2, transport_y, button_width, button_height, 'button', 'STOP', 'B')

        # Deck B waveform
        self.ui_elements['waveform_b'] = UIElement(right_section + 50, waveform_y, int(280 * scale_x), int(70 * scale_y), 'waveform', 'Waveform B', 'B')

        # Deck B EQ knobs
        eq_start_b = right_section + 80 * scale_x
        self.ui_elements['eq_high_b'] = UIElement(int(eq_start_b), eq_y, knob_size, knob_size, 'knob', 'HIGH', 'B')
        self.ui_elements['eq_mid_b'] = UIElement(int(eq_start_b + eq_spacing), eq_y, knob_size, knob_size, 'knob', 'MID', 'B')
        self.ui_elements['eq_low_b'] = UIElement(int(eq_start_b + eq_spacing * 2), eq_y, knob_size, knob_size, 'knob', 'LOW', 'B')

        # Deck B sliders
        self.ui_elements['tempo_b'] = UIElement(right_section + 280 * scale_x, tempo_vol_y, slider_width, int(80 * scale_y), 'slider', 'TEMPO', 'B')
        self.ui_elements['volume_b'] = UIElement(right_section + 320 * scale_x, tempo_vol_y, slider_width, int(80 * scale_y), 'slider', 'VOL', 'B')

        # Deck B tempo increment/decrement buttons
        self.ui_elements['tempo_up_b'] = UIElement(right_section + 250 * scale_x, tempo_vol_y, tempo_btn_size, tempo_btn_size, 'button', '+', 'B')
        self.ui_elements['tempo_down_b'] = UIElement(right_section + 250 * scale_x, tempo_vol_y + int(55 * scale_y), tempo_btn_size, tempo_btn_size, 'button', '-', 'B')

        # Center mixer controls
        crossfader_width = int(200 * scale_x)
        self.ui_elements['crossfader'] = UIElement(center_section - crossfader_width // 2, crossfader_y, crossfader_width, int(30 * scale_y), 'crossfader', 'CROSSFADER')

        # Master volume
        self.ui_elements['master_volume'] = UIElement(center_section - 10 * scale_x, tempo_vol_y, slider_width, int(80 * scale_y), 'slider', 'MASTER')

        # Load buttons
        self.ui_elements['load_a'] = UIElement(left_section + 100 * scale_x, load_y, int(100 * scale_x), int(30 * scale_y), 'button', 'LOAD A', 'A')
        self.ui_elements['load_b'] = UIElement(right_section + 100 * scale_x, load_y, int(100 * scale_x), int(30 * scale_y), 'button', 'LOAD B', 'B')

        # Initialize values
        self.ui_elements['master_volume'].value = self.master_volume
        self.ui_elements['crossfader'].value = self.crossfader_value

        for deck in ['A', 'B']:
            deck_lower = deck.lower()
            self.ui_elements[f'volume_{deck_lower}'].value = self.decks[deck]['volume']
            self.ui_elements[f'tempo_{deck_lower}'].value = 0.5  # 100% = middle
            self.ui_elements[f'eq_high_{deck_lower}'].value = 0.5
            self.ui_elements[f'eq_mid_{deck_lower}'].value = 0.5
            self.ui_elements[f'eq_low_{deck_lower}'].value = 0.5

    def update_turntables(self):
        """Update turntable rotation based on playback"""
        for deck in ['A', 'B']:
            turntable_key = f'turntable_{deck.lower()}'
            if turntable_key in self.ui_elements:
                turntable = self.ui_elements[turntable_key]

                # Spin turntable when playing
                if self.decks[deck]['is_playing'] and not self.decks[deck]['is_paused']:
                    # Rotation speed based on tempo
                    rotation_speed = 2.0 * self.decks[deck]['tempo']
                    turntable.turntable_angle += rotation_speed

                    # Keep angle in 0-360 range
                    if turntable.turntable_angle >= 360:
                        turntable.turntable_angle -= 360

    def detect_pinch(self, landmarks):
        """Detect pinch gesture"""
        if not landmarks:
            return False, (0, 0)

        thumb_tip = landmarks[4]
        index_tip = landmarks[8]

        thumb_x = int(thumb_tip.x * self.width)
        thumb_y = int(thumb_tip.y * self.height)
        index_x = int(index_tip.x * self.width)
        index_y = int(index_tip.y * self.height)

        distance = math.sqrt((thumb_x - index_x)**2 + (thumb_y - index_y)**2)
        is_pinching = distance < 30
        pinch_point = ((thumb_x + index_x) // 2, (thumb_y + index_y) // 2)

        return is_pinching, pinch_point

    def handle_ui_interaction(self, pinch_point, is_pinching):
        """Handle UI interactions"""
        if not is_pinching:
            return

        px, py = pinch_point
        current_time = time.time()

        for name, element in self.ui_elements.items():
            element.is_hovered = element.is_point_inside(px, py)

            if element.is_hovered and current_time - element.last_interaction > self.interaction_cooldown:
                element.is_active = True
                element.last_interaction = current_time

                if element.type == 'button':
                    self.handle_button_click(name)
                elif element.type in ['slider', 'crossfader']:
                    self.handle_slider_interaction(name, element, px, py)
                elif element.type == 'knob':
                    self.handle_knob_interaction(name, element, px, py)
                elif element.type == 'waveform':
                    self.handle_waveform_interaction(name, element, px)
            else:
                element.is_active = False

    def handle_button_click(self, button_name):
        """Handle button interactions"""
        if button_name.startswith('play_'):
            deck = button_name.split('_')[1].upper()
            self.play_deck(deck)
        elif button_name.startswith('pause_'):
            deck = button_name.split('_')[1].upper()
            self.pause_deck(deck)
        elif button_name.startswith('stop_'):
            deck = button_name.split('_')[1].upper()
            self.stop_deck(deck)
        elif button_name.startswith('load_'):
            deck = button_name.split('_')[1].upper()
            self.load_next_track(deck)
        elif button_name.startswith('tempo_up_'):
            deck = button_name.split('_')[2].upper()
            self.adjust_tempo(deck, 0.05)  # Increase tempo by 5%
        elif button_name.startswith('tempo_down_'):
            deck = button_name.split('_')[2].upper()
            self.adjust_tempo(deck, -0.05)  # Decrease tempo by 5%

    def adjust_tempo(self, deck, delta):
        """Adjust tempo for a deck by delta amount"""
        current_tempo = self.decks[deck]['tempo']
        new_tempo = max(0.5, min(1.5, current_tempo + delta))  # Clamp between 0.5x and 1.5x
        self.decks[deck]['tempo'] = new_tempo

        # Update the slider UI to reflect the new tempo
        slider_key = f'tempo_{deck.lower()}'
        if slider_key in self.ui_elements:
            # Convert tempo (0.5-1.5) back to slider value (0-1)
            self.ui_elements[slider_key].value = new_tempo - 0.5

        print(f"Deck {deck} tempo: {int(new_tempo * 100)}%")

    def handle_slider_interaction(self, slider_name, slider, px, py):
        """Handle slider interactions"""
        if slider.type == 'slider':
            # Vertical slider
            relative_y = py - slider.y
            new_value = max(0, min(1, 1 - (relative_y / slider.height)))
        else:
            # Horizontal crossfader
            relative_x = px - slider.x
            new_value = max(0, min(1, relative_x / slider.width))

        slider.value = new_value

        if slider_name == 'master_volume':
            self.master_volume = new_value
        elif slider_name == 'crossfader':
            self.crossfader_value = new_value
        elif slider_name.startswith('volume_'):
            deck = slider_name.split('_')[1].upper()
            self.decks[deck]['volume'] = new_value
        elif slider_name.startswith('tempo_'):
            deck = slider_name.split('_')[1].upper()
            # Tempo range: 0.5x to 1.5x (slider 0-1 maps to 0.5-1.5)
            self.decks[deck]['tempo'] = 0.5 + new_value

    def handle_knob_interaction(self, knob_name, knob, px, py):
        """Handle knob interactions"""
        center_x = knob.x + knob.width // 2
        center_y = knob.y + knob.height // 2

        # Calculate angle from center
        angle = math.degrees(math.atan2(py - center_y, px - center_x))
        # Normalize to 0-1 range
        normalized_angle = (angle + 135) % 360
        if normalized_angle > 270:
            normalized_angle = 270
        new_value = normalized_angle / 270

        knob.value = new_value

        if knob_name.startswith('eq_'):
            parts = knob_name.split('_')
            eq_band = parts[1]
            deck = parts[2].upper()
            self.decks[deck]['eq'][eq_band] = new_value

    def handle_waveform_interaction(self, waveform_name, waveform, px):
        """Handle waveform seeking"""
        if waveform_name.startswith('waveform_'):
            deck = waveform_name.split('_')[1].upper()
            relative_x = px - waveform.x
            seek_position = max(0, min(1, relative_x / waveform.width))

            if self.decks[deck]['duration'] > 0:
                new_position = seek_position * self.decks[deck]['duration']
                # Convert time to sample position
                if self.decks[deck]['audio_data'] is not None:
                    sample_position = int(new_position * self.sample_rate)
                    self.decks[deck]['position'] = sample_position
                    self.decks[deck]['phase_accumulator'] = 0

    def load_next_track(self, deck):
        """Load next available track to deck"""
        if self.songs:
            # Simple round-robin track loading
            current_index = getattr(self, f'current_song_{deck}', -1)
            next_index = (current_index + 1) % len(self.songs)
            setattr(self, f'current_song_{deck}', next_index)

            song = self.songs[next_index]
            self.decks[deck]['song_info'] = song

            if song['path']:
                # Load audio data
                try:
                    y, sr = librosa.load(song['path'], sr=self.sample_rate)
                    self.decks[deck]['audio_data'] = y
                    self.decks[deck]['duration'] = len(y) / self.sample_rate
                    self.decks[deck]['position'] = 0
                    self.decks[deck]['phase_accumulator'] = 0

                    # Load waveform data (downsampled for display)
                    waveform_data = y[::100]  # Downsample for display
                    self.decks[deck]['waveform_data'] = waveform_data
                    self.ui_elements[f'waveform_{deck.lower()}'].waveform_data = waveform_data

                    print(f"Loaded {song['title']} to deck {deck}")
                except Exception as e:
                    print(f"Error loading track: {e}")

    def apply_tempo_change(self, audio_data, deck, frames):
        """Apply tempo change using linear interpolation for smooth playback"""
        tempo = self.decks[deck]['tempo']
        phase_accumulator = self.decks[deck]['phase_accumulator']

        output = np.zeros(frames, dtype=np.float32)

        for i in range(frames):
            # Calculate the source sample position
            int_pos = int(phase_accumulator)
            frac_pos = phase_accumulator - int_pos

            # Bounds check
            if int_pos >= len(audio_data) - 1:
                break

            # Linear interpolation between samples
            if int_pos + 1 < len(audio_data):
                output[i] = audio_data[int_pos] * (1 - frac_pos) + audio_data[int_pos + 1] * frac_pos
            else:
                output[i] = audio_data[int_pos]

            # Advance phase accumulator by tempo
            phase_accumulator += tempo



        self.decks[deck]['phase_accumulator'] = phase_accumulator
        return output


    def audio_callback(self, outdata, frames, time, status):
        """Main audio callback - mix both decks with crossfader and volume controls"""
        if status:
            print(f"Audio callback status: {status}")

        # Initialize output buffer
        outdata.fill(0)

        # Process each deck
        deck_a_output = np.zeros(frames, dtype=np.float32)
        deck_b_output = np.zeros(frames, dtype=np.float32)

        # Deck A processing
        if (self.decks['A']['is_playing'] and not self.decks['A']['is_paused'] and
            self.decks['A']['audio_data'] is not None):

            deck_a_output = self.process_deck_audio('A', frames)

        # Deck B processing
        if (self.decks['B']['is_playing'] and not self.decks['B']['is_paused'] and
            self.decks['B']['audio_data'] is not None):

            deck_b_output = self.process_deck_audio('B', frames)

        # Apply crossfader mixing
        # Crossfader: 0 = A only, 0.5 = center (both equal), 1 = B only
        crossfader = self.crossfader_value

        # Calculate crossfader curves (smooth transition)
        if crossfader <= 0.5:
            # Left side: A fades from 1.0 to 0.5, B fades from 0.0 to 0.5
            a_gain = 1.0
            b_gain = crossfader * 2.0  # 0 to 1 as crossfader goes 0 to 0.5
        else:
            # Right side: A fades from 0.5 to 0.0, B fades from 0.5 to 1.0
            a_gain = 2.0 * (1.0 - crossfader)  # 1 to 0 as crossfader goes 0.5 to 1
            b_gain = 1.0

        # Apply crossfader gains
        mixed_output = (deck_a_output * a_gain) + (deck_b_output * b_gain)

        # Apply master volume
        mixed_output *= self.master_volume

        # Ensure output is in correct range and shape
        mixed_output = np.clip(mixed_output, -1.0, 1.0)

        # Handle mono to stereo conversion if needed
        if outdata.shape[1] == 2:  # Stereo output
            outdata[:, 0] = mixed_output[:frames]
            outdata[:, 1] = mixed_output[:frames]
        else:  # Mono output
            outdata[:, 0] = mixed_output[:frames]

        # Update waveform playback positions for display
        self.update_waveform_positions()

    def process_deck_audio(self, deck, frames):
        """Process audio for a single deck with tempo, volume, and EQ"""
        deck_data = self.decks[deck]

        if deck_data['audio_data'] is None:
            return np.zeros(frames, dtype=np.float32)

        # Apply tempo change
        if deck_data['tempo'] != 1.0:
            audio_output = self.apply_tempo_change(deck_data['audio_data'], deck, frames)
        else:
            # No tempo change - direct copy
            start_pos = int(deck_data['position'])
            end_pos = min(start_pos + frames, len(deck_data['audio_data']))

            audio_output = np.zeros(frames, dtype=np.float32)
            available_frames = end_pos - start_pos

            if available_frames > 0:
                audio_output[:available_frames] = deck_data['audio_data'][start_pos:end_pos]
                deck_data['position'] = end_pos

            # Stop playback if we've reached the end
            if end_pos >= len(deck_data['audio_data']):
                deck_data['is_playing'] = False
                deck_data['position'] = 0

        # Apply volume
        audio_output *= deck_data['volume']

        # Apply basic EQ (simplified 3-band)
        audio_output = self.apply_eq(audio_output, deck_data['eq'])

        return audio_output

    def apply_eq(self, audio_data, eq_settings):
        """Apply simple 3-band EQ (high, mid, low)"""
        # This is a simplified EQ implementation
        # In a real DJ mixer, you'd use proper filters

        # High: multiply by high setting (0.5 = neutral, 0 = cut, 1 = boost)
        high_gain = eq_settings['high'] * 2.0  # 0-2 range

        # Mid: multiply by mid setting
        mid_gain = eq_settings['mid'] * 2.0

        # Low: multiply by low setting
        low_gain = eq_settings['low'] * 2.0

        # Simple frequency-based gain adjustment
        # This is very basic - real EQ would use proper frequency filtering
        eq_gain = (high_gain + mid_gain + low_gain) / 3.0

        return audio_data * eq_gain

    def update_waveform_positions(self):
        """Update waveform display positions"""
        for deck in ['A', 'B']:
            if (self.decks[deck]['audio_data'] is not None and
                self.decks[deck]['duration'] > 0):

                # Calculate playback position as percentage
                if self.decks[deck]['tempo'] != 1.0:
                    # Use phase accumulator for tempo-adjusted position
                    sample_position = self.decks[deck]['phase_accumulator']
                else:
                    sample_position = self.decks[deck]['position']

                progress = sample_position / len(self.decks[deck]['audio_data'])
                progress = max(0, min(1, progress))

                waveform_element = self.ui_elements.get(f'waveform_{deck.lower()}')
                if waveform_element:
                    waveform_element.playback_position = progress

    def play_deck(self, deck):
        """Start playback on specified deck"""
        if self.decks[deck]['audio_data'] is not None:
            self.decks[deck]['is_playing'] = True
            self.decks[deck]['is_paused'] = False
            print(f"Playing deck {deck}")

    def pause_deck(self, deck):
        """Pause playback on specified deck"""
        self.decks[deck]['is_paused'] = not self.decks[deck]['is_paused']
        print(f"{'Paused' if self.decks[deck]['is_paused'] else 'Resumed'} deck {deck}")

    def stop_deck(self, deck):
        """Stop playback and reset position"""
        self.decks[deck]['is_playing'] = False
        self.decks[deck]['is_paused'] = False
        self.decks[deck]['position'] = 0
        self.decks[deck]['phase_accumulator'] = 0
        print(f"Stopped deck {deck}")

    def start_audio_stream(self):
        """Initialize and start the audio stream"""
        try:
            self.audio_stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=2,  # Stereo output
                callback=self.audio_callback,
                blocksize=self.buffer_size,
                dtype=np.float32
            )
            self.audio_stream.start()
            print("Audio stream started")
        except Exception as e:
            print(f"Error starting audio stream: {e}")

    def stop_audio_stream(self):
        """Stop the audio stream"""
        if self.audio_stream:
            self.audio_stream.stop()
            self.audio_stream.close()
            print("Audio stream stopped")

    def draw_song_info(self, frame):
        """Draw currently loaded song information - disabled per user request"""
        # Song titles are not displayed on turntables
        pass

    def draw_top_bar(self, frame):
        """Draw translucent top bar with chat toggle"""
        # Create translucent overlay for top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, self.top_bar_height), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Draw border
        cv2.line(frame, (0, self.top_bar_height), (self.width, self.top_bar_height), self.colors['text'], 1)

        # Draw chat button
        chat_btn_x = self.width - 150
        chat_btn_y = 5
        chat_btn_w = 140
        chat_btn_h = 30

        # Chat button (monochrome)
        btn_color = (200, 200, 200) if self.chat_visible else (100, 100, 100)
        cv2.rectangle(frame, (chat_btn_x, chat_btn_y), (chat_btn_x + chat_btn_w, chat_btn_y + chat_btn_h), btn_color, -1)
        cv2.rectangle(frame, (chat_btn_x, chat_btn_y), (chat_btn_x + chat_btn_w, chat_btn_y + chat_btn_h), (255, 255, 255), 1)

        # Chat button text (monospace font)
        chat_text = "CHAT" if not self.chat_visible else "CLOSE CHAT"
        cv2.putText(frame, chat_text, (chat_btn_x + 10, chat_btn_y + 20), cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 0, 0), 1)

        # Title (monospace font)
        cv2.putText(frame, "VIRTUAL DJ MIXER v2.0", (20, 28), cv2.FONT_HERSHEY_PLAIN, 1.5, self.colors['text'], 2)

    def draw_chat_dropdown(self, frame):
        """Draw translucent chat dropdown with monochrome aesthetic"""
        if not self.chat_visible:
            return

        # Chat box dimensions
        chat_x = self.width - 420
        chat_y = self.top_bar_height
        chat_w = 410
        chat_h = self.chat_dropdown_height

        # Monochrome colors for chat
        chat_bg = (25, 25, 25)
        chat_border = (150, 150, 150)
        chat_header = (220, 220, 220)
        chat_user = (180, 180, 180)
        chat_assistant = (255, 255, 255)
        chat_input_bg = (40, 40, 40)
        chat_placeholder = (100, 100, 100)

        # Create translucent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (chat_x, chat_y), (chat_x + chat_w, chat_y + chat_h), chat_bg, -1)
        cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)

        # Draw border
        cv2.rectangle(frame, (chat_x, chat_y), (chat_x + chat_w, chat_y + chat_h), chat_border, 2)

        # Draw chat header (monospace font)
        cv2.putText(frame, "ASSISTANT", (chat_x + 10, chat_y + 25), cv2.FONT_HERSHEY_PLAIN, 1.3, chat_header, 1)
        cv2.line(frame, (chat_x, chat_y + 35), (chat_x + chat_w, chat_y + 35), (80, 80, 80), 1)

        # Draw messages area
        msg_y = chat_y + 55
        max_msg_height = chat_h - 100

        for msg in self.chatbot.messages[-5:]:  # Show last 5 messages
            role = msg['role']
            text = msg['text']

            # Monochrome colors for user and assistant
            if role == 'user':
                color = chat_user
                prefix = "You: "
            else:
                color = chat_assistant
                prefix = "Assistant: "

            # Word wrap the text
            wrapped_lines = self.wrap_text(prefix + text, 45)

            for line in wrapped_lines:
                if msg_y < chat_y + max_msg_height:
                    cv2.putText(frame, line, (chat_x + 10, msg_y), cv2.FONT_HERSHEY_PLAIN, 1.0, color, 1)
                    msg_y += 18

            msg_y += 5  # Space between messages

        # Draw typing indicator if chatbot is typing
        if self.chatbot.is_typing:
            typing_text = self.chatbot.get_current_typing_text()
            wrapped_typing = self.wrap_text("Assistant: " + typing_text, 45)
            for line in wrapped_typing:
                if msg_y < chat_y + max_msg_height:
                    cv2.putText(frame, line, (chat_x + 10, msg_y), cv2.FONT_HERSHEY_PLAIN, 1.0, chat_assistant, 1)
                    msg_y += 18

        # Draw input area
        input_y = chat_y + chat_h - 40
        cv2.rectangle(frame, (chat_x + 10, input_y), (chat_x + chat_w - 10, input_y + 30), chat_input_bg, -1)
        cv2.rectangle(frame, (chat_x + 10, input_y), (chat_x + chat_w - 10, input_y + 30), chat_border, 1)

        # Input text with cursor (monospace font)
        input_display = self.chat_input_text + ("_" if self.chat_input_active else "")
        if not self.chat_input_text and not self.chat_input_active:
            input_display = "Type a message..."
            cv2.putText(frame, input_display, (chat_x + 20, input_y + 20), cv2.FONT_HERSHEY_PLAIN, 1.0, chat_placeholder, 1)
        else:
            cv2.putText(frame, input_display[-40:], (chat_x + 20, input_y + 20), cv2.FONT_HERSHEY_PLAIN, 1.0, chat_assistant, 1)

    def wrap_text(self, text, max_chars):
        """Wrap text to fit within max characters per line"""
        words = text.split(' ')
        lines = []
        current_line = ""

        for word in words:
            if len(current_line) + len(word) + 1 <= max_chars:
                current_line += (" " if current_line else "") + word
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word

        if current_line:
            lines.append(current_line)

        return lines if lines else [""]

    def handle_mouse_click(self, event, x, y, flags, param):
        """Handle mouse clicks for chat interface"""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Check if chat button clicked
            chat_btn_x = self.width - 150
            chat_btn_y = 5
            chat_btn_w = 140
            chat_btn_h = 30

            if chat_btn_x <= x <= chat_btn_x + chat_btn_w and chat_btn_y <= y <= chat_btn_y + chat_btn_h:
                self.chat_visible = not self.chat_visible
                return

            # Check if chat input area clicked
            if self.chat_visible:
                chat_x = self.width - 420
                chat_y = self.top_bar_height
                chat_h = self.chat_dropdown_height
                input_y = chat_y + chat_h - 40

                if chat_x + 10 <= x <= chat_x + 400 and input_y <= y <= input_y + 30:
                    self.chat_input_active = True
                else:
                    self.chat_input_active = False

    def draw_ui(self, frame):
        """Draw the complete DJ mixer UI"""

        # Draw all UI elements
        for element in self.ui_elements.values():
            element.draw(frame, self.colors)

        # Draw deck labels (monospace font)
        left_section = int(self.width * 0.05)
        right_section = int(self.width * 0.55)

        cv2.putText(frame, "DECK A", (left_section + 50, 80), cv2.FONT_HERSHEY_PLAIN, 2.0, self.colors['deck_a'], 2)
        cv2.putText(frame, "DECK B", (right_section + 50, 80), cv2.FONT_HERSHEY_PLAIN, 2.0, self.colors['deck_b'], 2)

        # Draw song info
        self.draw_song_info(frame)

        # Draw mixer status
        self.draw_mixer_info(frame)

        # Draw top bar
        self.draw_top_bar(frame)

        # Draw chat dropdown
        self.draw_chat_dropdown(frame)

    def draw_mixer_info(self, frame):
        """Draw mixer status information (monospace font)"""
        # Crossfader position
        if self.crossfader_value < 0.4:
            cf_text = "Crossfader: A"
        elif self.crossfader_value > 0.6:
            cf_text = "Crossfader: B"
        else:
            cf_text = "Crossfader: Center"

        cv2.putText(frame, cf_text, (self.width // 2 - 60, 600), cv2.FONT_HERSHEY_PLAIN, 1.2, self.colors['text'], 1)

        # Deck status
        for i, deck in enumerate(['A', 'B']):
            status = ""
            if self.decks[deck]['is_playing']:
                status = "PAUSED" if self.decks[deck]['is_paused'] else "PLAYING"
            else:
                status = "STOPPED"

            tempo_pct = int(self.decks[deck]['tempo'] * 100)
            volume_pct = int(self.decks[deck]['volume'] * 100)

            x_pos = int(self.width * 0.05) + 350 if deck == 'A' else int(self.width * 0.55) + 350
            y_base = 550

            cv2.putText(frame, f"Status: {status}", (x_pos, y_base), cv2.FONT_HERSHEY_PLAIN, 1.0, self.colors['text'], 1)
            cv2.putText(frame, f"Tempo: {tempo_pct}%", (x_pos, y_base + 20), cv2.FONT_HERSHEY_PLAIN, 1.0, self.colors['text'], 1)
            cv2.putText(frame, f"Volume: {volume_pct}%", (x_pos, y_base + 40), cv2.FONT_HERSHEY_PLAIN, 1.0, self.colors['text'], 1)

    def run(self):
        """Main application loop"""
        cap = cv2.VideoCapture(0)

        # Get camera resolution
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Setup UI after getting dimensions
        self.setup_ui()

        # Start audio stream
        self.start_audio_stream()

        # Load initial tracks
        self.load_next_track('A')
        self.load_next_track('B')

        # Set up mouse callback for chat interaction
        cv2.namedWindow('Virtual DJ Mixer')
        cv2.setMouseCallback('Virtual DJ Mixer', self.handle_mouse_click)

        print("Virtual DJ Mixer v1.0 started!")
        print("Use pinch gestures to interact with controls")
        print("Click the CHAT button to open the DJ Assistant")
        print("Press 'q' to quit")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)

                # Convert BGR to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)

                # Reset interaction states
                self.left_hand_pinch = False
                self.right_hand_pinch = False

                # Process hand landmarks
                if results.multi_hand_landmarks:
                    for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        # Draw hand landmarks
                        self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                        # Detect pinch gesture
                        is_pinching, pinch_point = self.detect_pinch(hand_landmarks.landmark)

                        if is_pinching:
                            # Determine which hand (simple heuristic based on x position)
                            if pinch_point[0] < self.width // 2:
                                self.left_hand_pinch = True
                                self.left_pinch_point = pinch_point
                            else:
                                self.right_hand_pinch = True
                                self.right_pinch_point = pinch_point

                            # Draw pinch indicator
                            cv2.circle(frame, pinch_point, 10, self.colors['accent'], -1)

                # Handle UI interactions
                if self.left_hand_pinch:
                    self.handle_ui_interaction(self.left_pinch_point, True)
                if self.right_hand_pinch:
                    self.handle_ui_interaction(self.right_pinch_point, True)

                # Update turntable rotations
                self.update_turntables()

                # Update chatbot typing animation
                self.chatbot.update()

                # Draw DJ mixer UI
                self.draw_ui(frame)

                # Display frame
                cv2.imshow('Virtual DJ Mixer', frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    break
                elif self.chat_input_active:
                    if key == 13:  # Enter key
                        if self.chat_input_text.strip():
                            self.chatbot.add_user_message(self.chat_input_text.strip())
                            self.chat_input_text = ""
                    elif key == 8:  # Backspace
                        self.chat_input_text = self.chat_input_text[:-1]
                    elif key != 255 and 32 <= key <= 126:  # Printable characters
                        self.chat_input_text += chr(key)

        except KeyboardInterrupt:
            print("Shutting down...")

        finally:
            # Cleanup
            self.stop_audio_stream()
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    mixer = VirtualDJMixer()
    mixer.run()
