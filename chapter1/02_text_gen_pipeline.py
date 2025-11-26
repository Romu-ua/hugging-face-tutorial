from transformers import pipeline

generator = pipeline("text-generation")
print(generator("In this course, we will teach you how to"))

"""
[{'generated_text': "In this course, we will teach you how to create, edit, and play a game of Call of Duty. 
This course is organized by the Director of Programming, Chris Danko.
\n\nCourse Length: 4 hours\n\nYou will learn how to create, edit, and play a game of Call of Duty. This course is organized by the Director of Programming, Chris Danko.
\n\nCourse Preparation: One to two months in length\n\nThe course is divided into two parts, each of which should take a year. You will learn how to create and edit a game of Call of Duty.
\n\nCourse Description:\n\nThis course provides you with the knowledge necessary to create, edit, and play a game of Call of Duty.
\n\nCourse Content:\n\nThe course contains a number of exercises. Each exercise is designed to be performed by one of the four Directors.
\n\nThe course begins with an exercise to create a game of Call of Duty. After the exercise, you will work on creating your game. You will learn how to get started in creating the game. You will learn how to create the game's controller and gamepad.
\n\nThe game begins with a game of Call of Duty. After the game, you will learn how to create the game. You will"}]
"""